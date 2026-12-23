// The conversation copy streams and events are pooled across threads (#3350, #3470): short-lived threads (the layer
// split's later stages run each prompt chunk on a fresh std::async thread) must not leave a stream and an event behind
// each.  Synthetic 4 KiB copies, no model; needs a CUDA device (skips, exit 77, without one).
#include "conversation_copy.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace strata::core::conversation_detail;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// one thread's work on device `dev`: a queued copy, the ordering event, a synchronous copy
bool one_thread(int dev, void* d, void* h, size_t bytes) {
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    if (copy_nonblocking(d, h, bytes, true) != cudaSuccess) return false;
    if (order_after_queued() != cudaSuccess) return false;
    if (copy_nonblocking(h, d, bytes, false) != cudaSuccess) return false;
    return cudaDeviceSynchronize() == cudaSuccess;
}

// A parked checkpoint must keep the prompt segment's chunk and loan, including later stages.
void check_copied_plans() {
    using strata::core::ConversationCheckpoint;
    ConversationCheckpoint c;
    c.ids = {1, 2, 3};
    c.plan = {2048, 0, 8192, 4096, 1.5, true, true};
    ConversationCheckpoint part;
    part.plan = {512, 3, 4096, 1024, 2.0, false, true};
    c.stage_parts.push_back(part);
    auto same = [](const auto& a, const auto& b) {
        return a.chunk == b.chunk && a.from == b.from && a.to == b.to && a.lend == b.lend &&
               a.pipe == b.pipe && a.single == b.single && a.chunked == b.chunked;
    };
    const auto copy = copy_checkpoint_beating(c);
    check(same(copy.plan, c.plan) && copy.stage_parts.size() == 1 &&
          same(copy.stage_parts[0].plan, part.plan), "a new checkpoint copy keeps the prompt plans");
    ConversationCheckpoint into;
    into.plan = {256, 9, 10, 32, 0.5, false, false};
    copy_checkpoint_into(into, c);
    check(same(into.plan, c.plan) && into.stage_parts.size() == 1 &&
          same(into.stage_parts[0].plan, part.plan), "a reused checkpoint copy keeps the prompt plans");
    c.plan = {};
    c.stage_parts[0].plan = {};
    copy_checkpoint_into(into, c);
    check(same(into.plan, c.plan) && same(into.stage_parts[0].plan, c.stage_parts[0].plan),
          "copying an unplanned checkpoint clears the previous plans");
}
}  // namespace

int main(int argc, char** argv) {
    check_copied_plans();
    if (argc == 2 && std::strcmp(argv[1], "--metadata-only") == 0) {
        std::printf("conversation_copy_streams_test: %d metadata checks passed (no device calls)\n", checks);
        return 0;
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        (void) cudaGetLastError();
        std::printf("conversation_copy_streams_test: no CUDA device, skipped\n");
        return 77;
    }
    constexpr size_t bytes = 4096;
    void* d = nullptr;
    check(cudaMalloc(&d, bytes) == cudaSuccess, "device buffer");
    std::vector<char> h(bytes, 7);

    // 0. #2409: what the first copy stream and event of a card cost, on a context that is warm (the buffer above is
    //    allocated, and on ROCm/HIP the first stream initializes the CLR/HSA queue pool once per process).
    {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
        cudaStream_t warm_s = nullptr;
        check(cudaStreamCreateWithFlags(&warm_s, cudaStreamNonBlocking) == cudaSuccess, "HIP warm-up stream");
        check(cudaStreamDestroy(warm_s) == cudaSuccess, "HIP warm-up stream destroy");
#endif
        bool fresh_ready = true;
        std::thread probe([&] { fresh_ready = copy_stream_ready(0); });
        probe.join();
        check(!fresh_ready, "before any copy no thread has a stream for the card (copy_stream_ready is false)");
        cudaDeviceSynchronize();
        size_t free0 = 0, free1 = 0, tot = 0;
        check(cudaMemGetInfo(&free0, &tot) == cudaSuccess, "free memory before the first stream");
        bool ok = false, ready_after = false;
        std::thread t([&] {
            ok = one_thread(0, d, h.data(), bytes);
            ready_after = copy_stream_ready(0);
        });
        t.join();
        check(ok && ready_after, "the first copy creates the stream, and the thread then has it");
        check(cudaMemGetInfo(&free1, &tot) == cudaSuccess, "free memory after the first stream");
        const long long used = (long long) free0 - (long long) free1;
        std::printf("conversation_copy_streams_test: the first copy stream + event of the card took %lld KiB of device memory\n",
                    used / 1024);
        // the restore's guard (program/conv_cache.hpp kRestoreFirstUseMib = 64) is 4x this bound
        check(used <= (16ll << 20), "a card's first copy stream and event take under 16 MiB");
        bool pooled = false;
        std::thread t2([&] { pooled = copy_stream_ready(0); });
        t2.join();
        check(pooled, "a finished thread's stream is in the pool: the next thread needs no new one");
    }

    // 1. 200 threads, one after the other (a chunk per std::async thread): the handles are reused, not created per thread
    const long s0 = copy_streams_created(), e0 = copy_events_created();
    for (int i = 0; i < 200; ++i) {
        bool ok = false;
        std::thread t([&] { ok = one_thread(0, d, h.data(), bytes); });
        t.join();
        check(ok, "a short-lived thread's copies succeed");
    }
    check(copy_streams_created() - s0 <= 1, "200 sequential threads create at most one stream");
    check(copy_events_created() - e0 <= 1, "200 sequential threads create at most one event");

    // 2. threads at the same time each have their own (the number is bounded by the concurrency)
    const long s1 = copy_streams_created();
    std::atomic<int> fails{0};
    for (int round = 0; round < 10; ++round) {
        std::vector<std::thread> ts;
        for (int k = 0; k < 6; ++k)
            ts.emplace_back([&] { for (int j = 0; j < 5; ++j) if (!one_thread(0, d, h.data(), bytes)) ++fails; });
        for (auto& t : ts) t.join();
    }
    check(fails.load() == 0, "concurrent threads' copies succeed");
    check(copy_streams_created() - s1 <= 6, "ten rounds of 6 concurrent threads create at most 6 more streams");

    // 2b. #10402: multi-MiB pageable host <-> GPU round-trip crossing multiple 2 MiB device boundaries (both aligned & unaligned)
    {
        constexpr size_t big_bytes = (5u << 20) + 12345u;
        constexpr size_t dev_pad = 4096u + 333u;
        void* d_big = nullptr;
        check(cudaMalloc(&d_big, big_bytes + dev_pad) == cudaSuccess, "#10402 multi-MiB device buffer");
        std::vector<uint8_t> h_src(big_bytes), h_dst(big_bytes, 0);
        for (size_t i = 0; i < big_bytes; ++i)
            h_src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
        uint8_t* d_ptr = static_cast<uint8_t*>(d_big) + dev_pad;
        check(copy_nonblocking(d_ptr, h_src.data(), big_bytes, false) == cudaSuccess, "#10402 H2D multi-MiB bounced copy");
        check(copy_nonblocking(h_dst.data(), d_ptr, big_bytes, false) == cudaSuccess, "#10402 D2H multi-MiB bounced copy");
        check(std::memcmp(h_src.data(), h_dst.data(), big_bytes) == 0, "#10402 multi-MiB round-trip bit-exact");
        cudaFree(d_big);
    }

    // 3. a second device has its own
    if (n_dev > 1) {
        const long s2 = copy_streams_created();
        for (int i = 0; i < 50; ++i) {
            bool ok = false;
            std::thread t([&] {
                ok = cudaSetDevice(1) == cudaSuccess;
                void* d1 = nullptr;
                ok = ok && cudaMalloc(&d1, bytes) == cudaSuccess && one_thread(1, d1, h.data(), bytes);
                if (d1) cudaFree(d1);
            });
            t.join();
            check(ok, "device 1: a short-lived thread's copies succeed");
        }
        check(copy_streams_created() - s2 <= 1, "device 1: 50 sequential threads create at most one stream");
    }
    cudaFree(d);
    std::printf("conversation_copy_streams_test: %d checks passed (%ld streams, %ld events created in all)\n", checks,
                copy_streams_created(), copy_events_created());
    return 0;
}
