// gfx906_launch_vram.cpp — MI50 (gfx906) R23 Launch Overhead Reduction.
//
// On AMD Instinct MI50 (gfx906, 32 GiB HBM2 behind a 16 GiB CPU-visible PCIe BAR),
// ROCm disables device-resident kernargs, so every kernel dispatch fetches its argument
// block across PCIe, and streaming large MoE weights evicts kernel instructions from L2.
//
// This module interposes HSA queue/executable/doorbell entry points (exported via
// ENABLE_EXPORTS ON in the `strata` executable) to apply two lossless optimizations:
//   1. STRATA_GFX906_R23_KARG (default 1): Copies host kernargs into a compact per-queue
//      CPU-visible VRAM byte-ring (default 4 MiB/queue -> 16 MiB for 4 queues, allocated
//      via amdgpu GEM without AMDGPU_GEM_CREATE_COHERENT for Linux 6.12+/7.x compatibility,
//      eagerly pre-faulted on queue creation) via WC _mm_stream_si128 + _mm_sfence() +
//      HDP_MEM_FLUSH_CNTL write+readback before ringing the AQL doorbell.
//   2. STRATA_GFX906_R23_CODE (default 1): Prepends a 256 B L2 code-prefetch stub in
//      executable VRAM in front of each gfx906 kernel so wave 0 of groups 0..chunks-1
//      loads the kernel's instructions into L2 via wide global_load_dword before jumping.
//
// Both optimizations auto-disable under STRATA_BIT_EXACT=1, have opt-out env switches
// (=0 -> zero-overhead passthrough), fall back gracefully to native HIP if any DRM/HSA
// call fails, and are compiled only on Linux x86-64 STRATA_HIP_GFX906 builds.

#include "strata/platform/gfx906_launch_vram.hpp"

#if defined(STRATA_HIP_GFX906) && defined(STRATA_GFX906_R23) && defined(__linux__) && defined(__x86_64__)

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <emmintrin.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// Strata's compiled gfx906 kernels reach up to 1688 B kernargs (hot decode gr_mid_* = 1400 B,
// gr_down_finish = 1624 B, copy_groups = 1688 B; max kernarg_segment_align = 8 B).
// Rounding each allocation up to 64 B keeps slots cache-line & 16 B WC-store aligned.
constexpr uint32_t MAX_KARG    = 2048;
constexpr uint32_t KARG_STRIDE = 64;
constexpr uint32_t STUB        = 256;
constexpr uint32_t KD          = 192;   // kernel descriptor offset inside STUB (64 B aligned)
constexpr uint32_t PAGE        = 4096;
constexpr int MAX_QUEUES       = 32;
constexpr int MAX_SLABS        = 64;

int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    return (v && v[0]) ? std::atoi(v) : def;
}

uint64_t next_pow2(uint64_t x) {
    if (x <= 1) return 1;
    --x;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    x |= x >> 32;
    return x + 1;
}

size_t choose_win_bytes() {
    int mib = env_int("STRATA_GFX906_R23_WIN_MIB", 4);
    if (mib < 1) mib = 1;
    if (mib > 64) mib = 64;
    return static_cast<size_t>(next_pow2(static_cast<uint64_t>(mib))) << 20;
}

// Function-local singleton avoids Static Initialization Order Fiasco when libamdhip64.so
// registers fatbins / freezes executables during shared-library .init_array before main().
struct Config {
    bool   bit_exact  = false;
    bool   want_karg  = false;
    bool   want_code  = false;
    bool   want_stats = false;
    bool   want_eager = true;
    size_t win_bytes  = 4u << 20;
    bool   active     = false;

    Config() {
        bit_exact  = env_int("STRATA_BIT_EXACT", 0) != 0;
        want_karg  = !bit_exact && (env_int("STRATA_GFX906_R23_KARG", 1) != 0);
        want_code  = !bit_exact && (env_int("STRATA_GFX906_R23_CODE", 1) != 0);
        want_stats = env_int("STRATA_GFX906_R23_STATS", 0) != 0;
        want_eager = env_int("STRATA_GFX906_R23_EAGER", 1) != 0;
        win_bytes  = choose_win_bytes();
        active     = want_karg || want_code || want_stats;
    }
};

const Config& cfg() {
    static const Config c;
    return c;
}

// Re-entrancy guard: prevents deadlock if ROCr internally invokes an intercepted HSA API
// from inside our hook (e.g. hsa_memory_copy or hsa_amd_interop_map_buffer).
thread_local bool tls_in_hook = false;
struct HookGuard {
    bool entered = false;
    HookGuard() {
        if (!tls_in_hook) {
            tls_in_hook = true;
            entered = true;
        }
    }
    ~HookGuard() {
        if (entered) tls_in_hook = false;
    }
    explicit operator bool() const { return entered; }
};

uint64_t now_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

struct Kernel {
    uint32_t args  = 0;
    uint32_t size  = 0;
    uint64_t entry = 0;
    uint64_t stub  = 0;
    uint64_t owner = 0;
};

struct Queue {
    std::mutex   mu;
    hsa_queue_t* q            = nullptr;
    uint32_t     q_size       = 0;
    uint64_t     bell         = 0;
    uint64_t     next         = 0;
    uint64_t     cursor       = 0;
    size_t       bytes        = 0;
    char*        cpu          = nullptr;
    char*        gpu          = nullptr;
    bool         tried        = false;
    uint64_t*    filled_at    = nullptr;
    uint32_t*    filled_off   = nullptr;
    uint64_t*    pkt_byte_pos = nullptr;
    int          last_slab    = 0;

    uint64_t n_all             = 0;
    uint64_t n_vram            = 0;
    uint64_t n_stub            = 0;
    uint32_t max_karg_bytes    = 0;
    uint64_t sum_karg_bytes    = 0;
    uint64_t n_skipped_size    = 0;
    uint64_t n_skipped_align   = 0;
    uint64_t n_skipped_null    = 0;
    uint64_t n_skipped_ring    = 0;
    uint64_t n_host_karg       = 0;
    uint64_t n_already_vram    = 0;
    uint64_t n_non_dispatch    = 0;
    uint64_t n_unknown_kernel  = 0;
    uint64_t n_doorbells       = 0;
    uint64_t max_batch         = 0;
    uint64_t n_clamped         = 0;
    uint64_t n_hdp_flushes     = 0;
    uint64_t db_screlease      = 0;
    uint64_t db_relaxed        = 0;
    uint64_t db_release        = 0;
    uint64_t db_silent_relaxed = 0;
    uint64_t db_silent_screl   = 0;
    uint64_t alloc_ns          = 0;
    uint64_t prefault_ns       = 0;
    uint64_t copy_ns           = 0;
    uint64_t hdp_ns            = 0;
    uint64_t pass2_ns          = 0;
};

struct PointerSlab {
    uintptr_t lo           = 0;
    uintptr_t hi           = 0;
    bool      is_vram      = false;
    uint32_t  ptr_type     = 0;
    uint32_t  global_flags = 0;
    uint32_t  alloc_flags  = 0;
};

// Heap-allocated never-destroyed state avoids both SIOF (early fatbin init) and
// SDOF (late HIP teardown dispatches/destroys after main() returns).
// Strict acyclic lock hierarchy: exec_mu -> queues_mu -> q.mu -> {slabs_mu, drm_mu}.
struct State {
    std::shared_mutex exec_mu;
    std::mutex        queues_mu;
    std::mutex        slabs_mu;
    std::mutex        drm_mu;

    Queue queues[MAX_QUEUES]{};
    std::atomic<int> n_queues{0};

    std::unordered_map<uint64_t, Kernel> kernels;

    std::atomic<uint64_t> gpu_handle{0};
    hsa_agent_t gpu{};
    hsa_amd_hdp_flush_t hdp{};
    int render_fd = -1;

    char*  stub_pool      = nullptr;
    size_t stub_pool_size = 0;
    size_t stub_pool_used = 0;

    PointerSlab slabs[MAX_SLABS]{};
    std::atomic<int> n_slabs{0};
    int slab_logs = 0;

    std::atomic<uint64_t> n_execs{0};
    std::atomic<uint64_t> n_kernels_reg{0};
    std::atomic<uint64_t> n_stubs_built{0};
    std::atomic<uint64_t> n_stubs_skip_last{0};
    std::atomic<uint64_t> n_stubs_skip_make{0};
    std::atomic<uint64_t> n_stubs_skip_exec{0};
    std::atomic<uint64_t> n_queues_created{0};
    std::atomic<uint64_t> total_window_bytes{0};
    std::atomic<uint64_t> global_dispatches{0};
    std::atomic<uint64_t> next_periodic_log{1000};
    std::atomic<bool>     banner_logged{false};
    std::atomic<bool>     exit_reported{false};
};

State& st() {
    static State* s = new State();
    return *s;
}

template <class F>
F real_sym(const char* name) {
    return reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
}

const char* ptr_type_str(uint32_t t) {
    switch (t) {
        case HSA_EXT_POINTER_TYPE_UNKNOWN:       return "UNKNOWN";
        case HSA_EXT_POINTER_TYPE_HSA:           return "HSA";
        case HSA_EXT_POINTER_TYPE_LOCKED:        return "LOCKED";
        case HSA_EXT_POINTER_TYPE_GRAPHICS:      return "GRAPHICS";
        case HSA_EXT_POINTER_TYPE_IPC:           return "IPC";
        case HSA_EXT_POINTER_TYPE_RESERVED_ADDR: return "RESERVED";
        case HSA_EXT_POINTER_TYPE_HSA_VMEM:      return "HSA_VMEM";
        default:                                 return "OTHER";
    }
}

void log_banner_once() {
    State& s = st();
    const Config& c = cfg();
    if (!s.banner_logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "strata gfx906: R23 launch accel active (KARG=%d CODE=%d WIN_MIB=%zu EAGER=%d STATS=%d)\n",
                     c.want_karg ? 1 : 0, c.want_code ? 1 : 0,
                     c.win_bytes >> 20, c.want_eager ? 1 : 0, c.want_stats ? 1 : 0);
        std::fflush(stderr);
    }
}

void print_stats_summary(const char* tag, bool per_queue) {
    const Config& c = cfg();
    if (!c.want_stats) return;
    State& s = st();
    const int nq = s.n_queues.load(std::memory_order_acquire);

    uint64_t t_all = 0, t_vram = 0, t_stub = 0, t_sum_ka = 0;
    uint32_t t_max_ka = 0;
    uint64_t t_sk_sz = 0, t_sk_al = 0, t_sk_nu = 0, t_sk_rg = 0;
    uint64_t t_host = 0, t_alvram = 0, t_nond = 0, t_unk = 0;
    uint64_t t_db = 0, t_maxb = 0, t_hdp = 0, t_clamp = 0;
    uint64_t t_screl = 0, t_relx = 0, t_rel = 0, t_srelx = 0, t_sscrel = 0;
    uint64_t t_alloc_ns = 0, t_pf_ns = 0, t_cp_ns = 0, t_hdp_ns = 0, t_p2_ns = 0;

    for (int i = 0; i < nq; ++i) {
        std::lock_guard<std::mutex> qlk(s.queues[i].mu);
        const Queue& q = s.queues[i];
        t_all += q.n_all;
        t_vram += q.n_vram;
        t_stub += q.n_stub;
        t_sum_ka += q.sum_karg_bytes;
        if (q.max_karg_bytes > t_max_ka) t_max_ka = q.max_karg_bytes;
        t_sk_sz += q.n_skipped_size;
        t_sk_al += q.n_skipped_align;
        t_sk_nu += q.n_skipped_null;
        t_sk_rg += q.n_skipped_ring;
        t_host += q.n_host_karg;
        t_alvram += q.n_already_vram;
        t_nond += q.n_non_dispatch;
        t_unk += q.n_unknown_kernel;
        t_db += q.n_doorbells;
        if (q.max_batch > t_maxb) t_maxb = q.max_batch;
        t_hdp += q.n_hdp_flushes;
        t_clamp += q.n_clamped;
        t_screl += q.db_screlease;
        t_relx += q.db_relaxed;
        t_rel += q.db_release;
        t_srelx += q.db_silent_relaxed;
        t_sscrel += q.db_silent_screl;
        t_alloc_ns += q.alloc_ns;
        t_pf_ns += q.prefault_ns;
        t_cp_ns += q.copy_ns;
        t_hdp_ns += q.hdp_ns;
        t_p2_ns += q.pass2_ns;

        if (per_queue && (q.n_doorbells > 0 || q.bytes > 0)) {
            std::fprintf(stderr,
                         "strata gfx906 r23[%s q%d]: q_size=%u win_mib=%.1f db=%" PRIu64
                         " n_all=%" PRIu64 " n_vram=%" PRIu64 " n_stub=%" PRIu64
                         " max_batch=%" PRIu64 " avg_karg=%.0f ring_full=%" PRIu64
                         " time_ms(alloc=%.2f prefault=%.2f copy=%.2f hdp=%.2f pass2=%.2f)\n",
                         tag, i, q.q_size, static_cast<double>(q.bytes) / (1024.0 * 1024.0),
                         q.n_doorbells, q.n_all, q.n_vram, q.n_stub, q.max_batch,
                         q.n_all ? static_cast<double>(q.sum_karg_bytes) / static_cast<double>(q.n_all) : 0.0,
                         q.n_skipped_ring,
                         static_cast<double>(q.alloc_ns) * 1e-6,
                         static_cast<double>(q.prefault_ns) * 1e-6,
                         static_cast<double>(q.copy_ns) * 1e-6,
                         static_cast<double>(q.hdp_ns) * 1e-6,
                         static_cast<double>(q.pass2_ns) * 1e-6);
        }
    }

    std::fprintf(stderr,
                 "strata gfx906 r23[%s]: n_all=%" PRIu64 " n_vram=%" PRIu64 " n_stub=%" PRIu64
                 " max_karg_bytes=%u avg_karg=%.0f n_skipped_size=%" PRIu64
                 " n_skipped_align=%" PRIu64 " n_skipped_null=%" PRIu64
                 " n_skipped_ring=%" PRIu64 " n_host_karg=%" PRIu64 " n_already_vram=%" PRIu64
                 " n_non_dispatch=%" PRIu64 " n_unknown_kernel=%" PRIu64 "\n"
                 "strata gfx906 r23[%s]: doorbells=%" PRIu64 " (screl=%" PRIu64 " relx=%" PRIu64
                 " rel=%" PRIu64 " sil_relx=%" PRIu64 " sil_screl=%" PRIu64 ")"
                 " max_batch=%" PRIu64 " hdp_flushes=%" PRIu64 " clamped=%" PRIu64
                 " queues=%" PRIu64 " window_mib=%.1f"
                 " execs=%" PRIu64 " kernels=%" PRIu64 " stubs_built=%" PRIu64
                 " stubs_skip(last=%" PRIu64 ",make=%" PRIu64 ",exec=%" PRIu64 ")"
                 " time_ms(alloc=%.2f prefault=%.2f copy=%.2f hdp=%.2f pass2=%.2f)\n",
                 tag, t_all, t_vram, t_stub,
                 t_max_ka, t_all ? static_cast<double>(t_sum_ka) / static_cast<double>(t_all) : 0.0,
                 t_sk_sz, t_sk_al, t_sk_nu, t_sk_rg, t_host, t_alvram, t_nond, t_unk,
                 tag, t_db, t_screl, t_relx, t_rel, t_srelx, t_sscrel,
                 t_maxb, t_hdp, t_clamp,
                 s.n_queues_created.load(std::memory_order_relaxed),
                 static_cast<double>(s.total_window_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                 s.n_execs.load(std::memory_order_relaxed),
                 s.n_kernels_reg.load(std::memory_order_relaxed),
                 s.n_stubs_built.load(std::memory_order_relaxed),
                 s.n_stubs_skip_last.load(std::memory_order_relaxed),
                 s.n_stubs_skip_make.load(std::memory_order_relaxed),
                 s.n_stubs_skip_exec.load(std::memory_order_relaxed),
                 static_cast<double>(t_alloc_ns) * 1e-6,
                 static_cast<double>(t_pf_ns) * 1e-6,
                 static_cast<double>(t_cp_ns) * 1e-6,
                 static_cast<double>(t_hdp_ns) * 1e-6,
                 static_cast<double>(t_p2_ns) * 1e-6);
    std::fflush(stderr);
}

void report_on_exit() {
    const Config& c = cfg();
    State& s = st();
    if (!c.want_stats || !s.banner_logged.load(std::memory_order_relaxed)) return;
    if (s.exit_reported.exchange(true, std::memory_order_relaxed)) return;
    print_stats_summary("exit", true);
}

void ensure_atexit() {
    static const int once = std::atexit(report_on_exit);
    (void)once;
}

bool fail_msg(const char* what) {
    const int e = errno;
    std::fprintf(stderr,
                 "strata gfx906 r23: %s failed (errno=%d: %s), launch arguments stay in host memory\n",
                 what, e, std::strerror(e));
    std::fflush(stderr);
    return false;
}

hsa_status_t first_gfx906(hsa_agent_t a, void* data) {
    hsa_device_type_t dev_type{};
    char name[64]{};
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &dev_type) != HSA_STATUS_SUCCESS ||
        dev_type != HSA_DEVICE_TYPE_GPU ||
        hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS ||
        std::strcmp(name, "gfx906") != 0) {
        return HSA_STATUS_SUCCESS;
    }
    *static_cast<hsa_agent_t*>(data) = a;
    return HSA_STATUS_INFO_BREAK;
}

bool ensure_target() {
    State& s = st();
    if (s.gpu_handle.load(std::memory_order_acquire) != 0) return true;
    std::lock_guard<std::mutex> g(s.drm_mu);
    if (!s.gpu.handle) {
        hsa_iterate_agents(first_gfx906, &s.gpu);
        if (s.gpu.handle) {
            s.gpu_handle.store(s.gpu.handle, std::memory_order_release);
        }
    }
    return s.gpu.handle != 0;
}

bool is_kernarg_in_vram(const void* ptr, int& hint_slab) {
    State& s = st();
    const Config& c = cfg();
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const int ns = s.n_slabs.load(std::memory_order_acquire);
    if (hint_slab >= 0 && hint_slab < ns) {
        if (addr >= s.slabs[hint_slab].lo && addr < s.slabs[hint_slab].hi) {
            return s.slabs[hint_slab].is_vram;
        }
    }
    for (int i = 0; i < ns; ++i) {
        if (addr >= s.slabs[i].lo && addr < s.slabs[i].hi) {
            hint_slab = i;
            return s.slabs[i].is_vram;
        }
    }

    std::lock_guard<std::mutex> slk(s.slabs_mu);
    const int ns2 = s.n_slabs.load(std::memory_order_relaxed);
    for (int i = 0; i < ns2; ++i) {
        if (addr >= s.slabs[i].lo && addr < s.slabs[i].hi) {
            hint_slab = i;
            return s.slabs[i].is_vram;
        }
    }

    hsa_amd_pointer_info_t pi{};
    pi.size = sizeof(pi);
    const hsa_status_t ret = hsa_amd_pointer_info(ptr, &pi, nullptr, nullptr, nullptr);
    if (ret != HSA_STATUS_SUCCESS || pi.type == HSA_EXT_POINTER_TYPE_UNKNOWN) {
        if (c.want_stats) {
            static bool logged_unknown = false;
            if (!logged_unknown) {
                logged_unknown = true;
                std::fprintf(stderr,
                             "strata gfx906 r23: kernarg ptr=%p pointer_info st=%d type=UNKNOWN (treating as HOST)\n",
                             ptr, static_cast<int>(ret));
                std::fflush(stderr);
            }
        }
        return false;
    }

    const uint64_t gh = s.gpu_handle.load(std::memory_order_relaxed);
    const bool owner_is_gpu = (gh != 0 && pi.agentOwner.handle == gh);
    const bool is_vram = owner_is_gpu &&
                         (pi.type == HSA_EXT_POINTER_TYPE_HSA ||
                          pi.type == HSA_EXT_POINTER_TYPE_IPC ||
                          pi.type == HSA_EXT_POINTER_TYPE_HSA_VMEM ||
                          pi.type == HSA_EXT_POINTER_TYPE_GRAPHICS);

    uintptr_t base = 0;
    const uintptr_t ab = reinterpret_cast<uintptr_t>(pi.agentBaseAddress);
    const uintptr_t hb = reinterpret_cast<uintptr_t>(pi.hostBaseAddress);
    if (ab && pi.sizeInBytes && addr >= ab && addr < ab + pi.sizeInBytes) {
        base = ab;
    } else if (hb && pi.sizeInBytes && addr >= hb && addr < hb + pi.sizeInBytes) {
        base = hb;
    }

    if (base != 0 && pi.sizeInBytes >= 4096) {
        const int idx = (ns2 < MAX_SLABS) ? ns2 : (MAX_SLABS - 1);
        s.slabs[idx] = PointerSlab{
            base, base + pi.sizeInBytes, is_vram,
            static_cast<uint32_t>(pi.type), pi.global_flags, pi.alloc_flags
        };
        if (ns2 < MAX_SLABS) {
            s.n_slabs.store(ns2 + 1, std::memory_order_release);
        }
        hint_slab = idx;
        if (c.want_stats && s.slab_logs < MAX_SLABS) {
            ++s.slab_logs;
            std::fprintf(stderr,
                         "strata gfx906 r23: kernarg slab #%d [0x%" PRIxPTR "+%.2f MiB] loc=%s "
                         "type=%s owner=%s global_flags=0x%x alloc_flags=0x%x\n",
                         idx, base, static_cast<double>(pi.sizeInBytes) / (1024.0 * 1024.0),
                         is_vram ? "VRAM" : "HOST",
                         ptr_type_str(static_cast<uint32_t>(pi.type)),
                         owner_is_gpu ? "GPU" : "CPU/OTHER",
                         pi.global_flags, pi.alloc_flags);
            std::fflush(stderr);
        }
    }
    return is_vram;
}

bool ensure_drm_and_hdp() {
    State& s = st();
    std::lock_guard<std::mutex> g(s.drm_mu);
    if (!s.hdp.HDP_MEM_FLUSH_CNTL) {
        if (hsa_agent_get_info(s.gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_HDP_FLUSH), &s.hdp) != HSA_STATUS_SUCCESS ||
            !s.hdp.HDP_MEM_FLUSH_CNTL) {
            errno = ENODEV;
            return fail_msg("querying HDP flush register");
        }
    }
    if (s.render_fd < 0) {
        uint32_t bdf = 0, dom = 0;
        hsa_agent_get_info(s.gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdf);
        hsa_agent_get_info(s.gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN), &dom);
        char want[32], path[64], link[256];
        std::snprintf(want, sizeof(want), "%04x:%02x:%02x.%u",
                      dom, (bdf >> 8) & 255u, (bdf >> 3) & 31u, bdf & 7u);
        for (int i = 128; i < 192 && s.render_fd < 0; ++i) {
            std::snprintf(path, sizeof(path), "/sys/class/drm/renderD%d/device", i);
            const ssize_t n = readlink(path, link, sizeof(link) - 1);
            if (n <= 0) continue;
            link[n] = '\0';
            if (const char* b = std::strrchr(link, '/'); b && std::strcmp(b + 1, want) == 0) {
                std::snprintf(path, sizeof(path), "/dev/dri/renderD%d", i);
                s.render_fd = open(path, O_RDWR | O_CLOEXEC);
                break;
            }
        }
        if (s.render_fd < 0) return fail_msg("opening the render node");
    }
    return true;
}

// Allocate and pre-fault a compact CPU-visible VRAM byte-ring for queue `q`. Caller holds `q.mu`.
bool alloc_window_locked(Queue& q) {
    if (q.cpu) return true;
    q.tried = true;
    const Config& c = cfg();
    State& s = st();
    const uint64_t t0 = c.want_stats ? now_ns() : 0;

    if (!ensure_drm_and_hdp()) return false;

    const size_t bytes = c.win_bytes;
    drm_amdgpu_gem_create gc{};
    gc.in.bo_size      = bytes;
    gc.in.alignment    = 2ull << 20;
    gc.in.domains      = AMDGPU_GEM_DOMAIN_VRAM;
    // Omit AMDGPU_GEM_CREATE_COHERENT (rejected with EINVAL by in-tree amdgpu on Linux 6.12+/7.x).
    // Ordering is enforced explicitly via _mm_stream_si128 + _mm_sfence() + HDP_MEM_FLUSH_CNTL readback.
    gc.in.domain_flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;
    if (ioctl(s.render_fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &gc) != 0) {
        return fail_msg("allocating the VRAM window (GEM_CREATE)");
    }

    drm_amdgpu_gem_mmap m{};
    m.in.handle = gc.out.handle;
    void* cpu = MAP_FAILED;
    if (ioctl(s.render_fd, DRM_IOCTL_AMDGPU_GEM_MMAP, &m) == 0) {
        cpu = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, s.render_fd, m.out.addr_ptr);
    }

    drm_prime_handle ph{};
    ph.handle = gc.out.handle;
    ph.flags  = DRM_CLOEXEC | DRM_RDWR;
    ph.fd     = -1;
    const bool shared = (cpu != MAP_FAILED) && (ioctl(s.render_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ph) == 0);

    drm_gem_close cl{};
    cl.handle = gc.out.handle;
    ioctl(s.render_fd, DRM_IOCTL_GEM_CLOSE, &cl);

    size_t sz = 0;
    void* g = nullptr;
    const bool mapped = shared &&
                        (hsa_amd_interop_map_buffer(1, &s.gpu, ph.fd, 0, &sz, &g, nullptr, nullptr) == HSA_STATUS_SUCCESS) &&
                        (g != nullptr);
    if (ph.fd >= 0) close(ph.fd);

    if (!mapped || sz < bytes || (reinterpret_cast<uintptr_t>(g) % KARG_STRIDE) != 0) {
        if (mapped) hsa_amd_interop_unmap_buffer(g);
        if (cpu != MAP_FAILED) munmap(cpu, bytes);
        errno = EFAULT;
        return fail_msg("mapping the VRAM window (HSA interop)");
    }

    if (!q.filled_at)    q.filled_at    = static_cast<uint64_t*>(std::calloc(q.q_size, sizeof(uint64_t)));
    if (!q.filled_off)   q.filled_off   = static_cast<uint32_t*>(std::calloc(q.q_size, sizeof(uint32_t)));
    if (!q.pkt_byte_pos) q.pkt_byte_pos = static_cast<uint64_t*>(std::calloc(q.q_size, sizeof(uint64_t)));
    if (!q.filled_at || !q.filled_off || !q.pkt_byte_pos) {
        hsa_amd_interop_unmap_buffer(g);
        munmap(cpu, bytes);
        errno = ENOMEM;
        return fail_msg("allocating queue tracking arrays");
    }

    const uint64_t t_pf0 = c.want_stats ? now_ns() : 0;
    // Pre-fault every 4 KiB BAR page once so zero ttm_bo_vm_fault page faults occur during decode.
    volatile char* vc = static_cast<volatile char*>(cpu);
    for (size_t off = 0; off < bytes; off += 4096u) {
        vc[off] = 0;
    }
    _mm_sfence();
    *reinterpret_cast<volatile uint32_t*>(s.hdp.HDP_MEM_FLUSH_CNTL) = 1u;
    (void)*reinterpret_cast<volatile uint32_t*>(s.hdp.HDP_MEM_FLUSH_CNTL);

    if (c.want_stats) {
        const uint64_t t1 = now_ns();
        q.alloc_ns    += (t_pf0 - t0);
        q.prefault_ns += (t1 - t_pf0);
    }

    q.gpu   = static_cast<char*>(g);
    q.cpu   = static_cast<char*>(cpu);
    q.bytes = bytes;
    s.total_window_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (c.want_stats) {
        std::fprintf(stderr,
                     "strata gfx906 r23: allocated KARG ring q=%p q_size=%u win_mib=%.1f"
                     " alloc_ms=%.2f prefault_ms=%.2f cpu=%p gpu=%p\n",
                     static_cast<void*>(q.q), q.q_size,
                     static_cast<double>(bytes) / (1024.0 * 1024.0),
                     static_cast<double>(q.alloc_ns) * 1e-6,
                     static_cast<double>(q.prefault_ns) * 1e-6,
                     static_cast<void*>(q.cpu), static_cast<void*>(q.gpu));
        std::fflush(stderr);
    }
    return true;
}

// ---- R23_CODE: L2 code-prefetch stubs ----

hsa_status_t find_vram_pool(hsa_amd_memory_pool_t p, void* data) {
    hsa_amd_segment_t seg{};
    uint32_t flags = 0;
    if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS ||
        hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    if (seg != HSA_AMD_SEGMENT_GLOBAL || !(flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)) {
        return HSA_STATUS_SUCCESS;
    }
    *static_cast<hsa_amd_memory_pool_t*>(data) = p;
    return HSA_STATUS_INFO_BREAK;
}

bool make_stub(const uint32_t* kd, const Kernel& k, uint32_t* w) {
    const uint32_t rsrc1 = kd[12];
    const uint32_t rsrc2 = kd[13];
    const uint32_t props = kd[14];
    const uint32_t size  = k.size;
    const uint32_t n     = ((rsrc1 & 63u) + 1u) * 4u;
    const uint32_t sgprs = 16u * (1u + ((rsrc1 >> 7) & 7u));
    const uint32_t user  = (rsrc2 >> 1) & 31u;
    const uint32_t ids   = static_cast<uint32_t>(__builtin_popcount((rsrc2 >> 7) & 7u));
    const uint32_t live  = user + ids + ((rsrc2 >> 10) & 1u) + (rsrc2 & 1u);

    if (((props >> 16) & 0x1fu) != 0) return false;
    if (size < 256u || n < 8u || n > 256u || ids == 0u || live + 2u > sgprs) return false;

    const uint32_t a      = n - 2u;
    const uint32_t v      = n - 1u;
    const uint32_t chunks = std::min<uint32_t>((size + PAGE - 1u) / PAGE, 64u);

    uint32_t p = 0;
    auto o   = [&](uint32_t x) { w[p++] = x; };
    auto inl = [](uint32_t x) -> uint32_t { return 128u + x; };
    constexpr uint32_t M0 = 124u;
    auto enter = [&] {
        o(0xBEEA00FFu); o(static_cast<uint32_t>(k.entry));
        o(0xBEEB00FFu); o(static_cast<uint32_t>(k.entry >> 32));
        o(0xBE801D6Au);
    };

    o(0x7ED40500u);
    o(0xBF07806Au);
    o(0xBF840005u);
    const uint32_t out = p;
    enter();

    o(0xBEFC0000u | user);
    for (uint32_t i = 1; i < ids; ++i) {
        o(0x80000000u | (M0 << 16) | ((user + i) << 8) | M0);
    }
    o(0xBF080000u | (inl(chunks - 1u) << 8) | M0);
    const uint32_t branch_off = (out - p - 1u) & 0xffffu;
    o(0xBF850000u | branch_off);

    const uint32_t start = (size < PAGE) ? 0u : (size - PAGE);
    o(0x8E7C8C7Cu);
    o(0x83FCFF7Cu); o(start);
    o(0x806AFF7Cu); o(static_cast<uint32_t>(k.entry));
    o(0x826BFF80u); o(static_cast<uint32_t>(k.entry >> 32));

    o(0xD28C0000u | a); o(0x000100C1u);
    o(0xD28D0000u | a); o(0x000200C1u | ((256u + a) << 9));
    o(0x24000000u | (a << 17) | (a << 9) | inl(6u));
    if (size < PAGE) {
        o(0x1C0000FFu | (a << 17) | (a << 9));
        o((size - 4u) & ~63u);
    }
    o(0xDC508000u); o(0x006A0000u | (v << 24) | a);
    o(0xBF8C0F70u);
    enter();

    if (p * 4u > KD) return false;
    std::memcpy(w + KD / 4, kd, 64);
    const int64_t back = -static_cast<int64_t>(KD);
    std::memcpy(w + KD / 4 + 4, &back, 8);
    return true;
}

struct FoundSymbols {
    std::vector<uint64_t> kd;
};

hsa_status_t collect_symbol(hsa_executable_t e, hsa_agent_t, hsa_executable_symbol_t sym, void* data) {
    hsa_symbol_kind_t kind{};
    if (hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &kind) != HSA_STATUS_SUCCESS ||
        kind != HSA_SYMBOL_KIND_KERNEL) {
        return HSA_STATUS_SUCCESS;
    }
    uint64_t kd = 0;
    uint32_t karg_sz = 0;
    if (hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kd) != HSA_STATUS_SUCCESS ||
        hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &karg_sz) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    State& s = st();
    Kernel& k = s.kernels[kd];
    k = {};
    k.owner = e.handle;
    k.args  = karg_sz;
    s.n_kernels_reg.fetch_add(1, std::memory_order_relaxed);
    static_cast<FoundSymbols*>(data)->kd.push_back(kd);
    return HSA_STATUS_SUCCESS;
}

void build_stubs_for_bucket(const std::vector<uint64_t>& bucket, uint64_t base, uint64_t end) {
    State& s = st();
    if (bucket.size() < 2) {
        s.n_stubs_skip_exec.fetch_add(bucket.size(), std::memory_order_relaxed);
        return;
    }
    const uint64_t lo = *std::min_element(bucket.begin(), bucket.end());
    const uint64_t hi = *std::max_element(bucket.begin(), bucket.end()) + 64u;
    if (!base || base > lo || hi > end || (hi - lo) > (64u << 20) || (lo & 3u) != 0 || ((hi - lo) & 3u) != 0) {
        s.n_stubs_skip_exec.fetch_add(bucket.size(), std::memory_order_relaxed);
        return;
    }

    std::vector<uint32_t> kd_buf((hi - lo) / 4u);
    if (hsa_memory_copy(kd_buf.data(), reinterpret_cast<void*>(lo), hi - lo) != HSA_STATUS_SUCCESS) {
        s.n_stubs_skip_exec.fetch_add(bucket.size(), std::memory_order_relaxed);
        return;
    }

    std::vector<uint64_t> entry;
    entry.reserve(bucket.size());
    for (uint64_t d : bucket) {
        if ((d & 3u) != 0) {
            s.n_stubs_skip_exec.fetch_add(bucket.size(), std::memory_order_relaxed);
            return;
        }
        int64_t delta = 0;
        std::memcpy(&delta, &kd_buf[(d - lo) / 4u + 4u], 8);
        const uint64_t x = static_cast<uint64_t>(static_cast<int64_t>(d) + delta);
        if (x < base || x >= end || (x % 256u) != 0) {
            s.n_stubs_skip_exec.fetch_add(bucket.size(), std::memory_order_relaxed);
            return;
        }
        entry.push_back(x);
    }

    std::vector<uint64_t> sorted_entries = entry;
    std::sort(sorted_entries.begin(), sorted_entries.end());

    const size_t need = bucket.size() * STUB;
    if (s.stub_pool_used + need > s.stub_pool_size) {
        hsa_amd_memory_pool_t p{};
        hsa_amd_agent_iterate_memory_pools(s.gpu, find_vram_pool, &p);
        s.stub_pool_size = (std::max<size_t>(need, 2u << 20) + 0x1fffffull) & ~0x1fffffull;
        s.stub_pool_used = 0;
        if (!p.handle ||
            hsa_amd_memory_pool_allocate(p, s.stub_pool_size, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG,
                                         reinterpret_cast<void**>(&s.stub_pool)) != HSA_STATUS_SUCCESS) {
            s.stub_pool_size = 0;
            s.n_stubs_skip_exec.fetch_add(bucket.size(), std::memory_order_relaxed);
            return;
        }
    }

    std::vector<uint32_t> w(need / 4u, 0u);
    std::vector<std::pair<uint64_t, uint64_t>> made;
    made.reserve(bucket.size());
    for (size_t i = 0; i < bucket.size(); ++i) {
        const auto nx = std::upper_bound(sorted_entries.begin(), sorted_entries.end(), entry[i]);
        if (nx == sorted_entries.end() || (*nx - entry[i]) > (1u << 20)) {
            s.n_stubs_skip_last.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        Kernel& k = s.kernels[bucket[i]];
        k.entry = entry[i];
        k.size  = static_cast<uint32_t>(*nx - entry[i]);
        if (make_stub(&kd_buf[(bucket[i] - lo) / 4u], k, &w[made.size() * (STUB / 4u)])) {
            made.push_back({bucket[i], reinterpret_cast<uint64_t>(s.stub_pool) + s.stub_pool_used + made.size() * STUB});
        } else {
            s.n_stubs_skip_make.fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (made.empty()) return;
    if (hsa_memory_copy(s.stub_pool + s.stub_pool_used, w.data(), made.size() * STUB) != HSA_STATUS_SUCCESS) {
        return;
    }
    for (const auto& m : made) {
        s.kernels[m.first].stub = m.second;
    }
    s.stub_pool_used += made.size() * STUB;
    s.n_stubs_built.fetch_add(made.size(), std::memory_order_relaxed);
}

void on_executable_frozen(hsa_executable_t e) {
    State& s = st();
    const Config& c = cfg();
    std::unique_lock<std::shared_mutex> elk(s.exec_mu);
    if (!ensure_target()) return;
    log_banner_once();
    ensure_atexit();
    s.n_execs.fetch_add(1, std::memory_order_relaxed);

    FoundSymbols f;
    hsa_executable_iterate_agent_symbols(e, s.gpu, collect_symbol, &f);
    if (!c.want_code || f.kd.empty()) return;

    struct AllocBucket {
        uint64_t base = 0;
        uint64_t end  = 0;
        std::vector<uint64_t> kds;
    };
    std::vector<AllocBucket> buckets;
    for (uint64_t d : f.kd) {
        bool placed = false;
        for (auto& b : buckets) {
            if (d >= b.base && d + 64u <= b.end) {
                b.kds.push_back(d);
                placed = true;
                break;
            }
        }
        if (placed) continue;
        hsa_amd_pointer_info_t pi{};
        pi.size = sizeof(pi);
        if (hsa_amd_pointer_info(reinterpret_cast<void*>(d), &pi, nullptr, nullptr, nullptr) != HSA_STATUS_SUCCESS) {
            s.n_stubs_skip_exec.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        const uint64_t base = reinterpret_cast<uint64_t>(pi.agentBaseAddress);
        const uint64_t end  = base + pi.sizeInBytes;
        if (!base || d < base || d + 64u > end) {
            s.n_stubs_skip_exec.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        buckets.push_back(AllocBucket{base, end, {d}});
    }

    for (const auto& b : buckets) {
        build_stubs_for_bucket(b.kds, b.base, b.end);
    }
}

const Kernel* find_kernel_locked(const hsa_kernel_dispatch_packet_t* p) {
    State& s = st();
    const auto it = s.kernels.find(p->kernel_object);
    return (it == s.kernels.end()) ? nullptr : &it->second;
}

enum DoorbellKind { DB_SCREL, DB_RELX, DB_REL, DB_SIL_RELX, DB_SIL_SCREL };

void on_doorbell(hsa_signal_t sig, int64_t v, DoorbellKind kind) {
    if (!sig.handle) return;
    State& s = st();
    const Config& c = cfg();
    const int nq = s.n_queues.load(std::memory_order_acquire);
    for (int i = 0; i < nq; ++i) {
        if (__atomic_load_n(&s.queues[i].bell, __ATOMIC_RELAXED) != sig.handle) continue;

        std::shared_lock<std::shared_mutex> elk(s.exec_mu);
        std::unique_lock<std::mutex> qlk(s.queues[i].mu);
        Queue& q = s.queues[i];
        if (!q.q || __atomic_load_n(&q.bell, __ATOMIC_RELAXED) != sig.handle) return;

        ++q.n_doorbells;
        switch (kind) {
            case DB_SCREL:     ++q.db_screlease; break;
            case DB_RELX:      ++q.db_relaxed; break;
            case DB_REL:       ++q.db_release; break;
            case DB_SIL_RELX:  ++q.db_silent_relaxed; break;
            case DB_SIL_SCREL: ++q.db_silent_screl; break;
        }

        uint64_t from = q.next;
        if (v < static_cast<int64_t>(from)) return;
        const uint64_t uv = static_cast<uint64_t>(v);
        uint64_t count = uv - from + 1u;
        if (count > q.q_size) {
            from = uv - q.q_size + 1u;
            count = q.q_size;
            ++q.n_clamped;
        }
        if (count > q.max_batch) q.max_batch = count;

        const uint64_t qmask = static_cast<uint64_t>(q.q_size) - 1u;
        bool any_copied = false;
        uint64_t local_dispatches = 0;

        // Pass 1 (KARG only): copy eligible host kernargs into the compact VRAM byte-ring.
        if (c.want_karg) {
            const uint64_t t_cp0 = c.want_stats ? now_ns() : 0;
            const uint64_t rptr = hsa_queue_load_read_index_relaxed(q.q);
            const bool have_oldest = (from > rptr) && ((from - rptr) < q.q_size);
            const bool queue_saturated = (from > rptr) && ((from - rptr) >= q.q_size);

            for (uint64_t at = from; at <= uv; ++at) {
                if (q.pkt_byte_pos) q.pkt_byte_pos[at & qmask] = q.cursor;

                auto* p = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(q.q->base_address) + (at & qmask);
                if ((__atomic_load_n(&p->header, __ATOMIC_ACQUIRE) & 0xffu) != HSA_PACKET_TYPE_KERNEL_DISPATCH) continue;
                const Kernel* k = find_kernel_locked(p);
                if (!k) continue;

                if (!q.tried) {
                    alloc_window_locked(q);
                    if (q.pkt_byte_pos) q.pkt_byte_pos[at & qmask] = q.cursor;
                }
                if (!q.cpu || !q.filled_at || !q.filled_off || !q.pkt_byte_pos) break;

                void* const ka = p->kernarg_address;
                if (!ka || (reinterpret_cast<uintptr_t>(ka) & 15u) != 0 || k->args == 0 || k->args > MAX_KARG) continue;
                if (is_kernarg_in_vram(ka, q.last_slab)) continue;

                const uint32_t alloc_sz = (k->args + (KARG_STRIDE - 1u)) & ~(KARG_STRIDE - 1u);
                const uint64_t bmask = q.bytes - 1u;
                uint64_t cand = q.cursor;
                if ((cand & bmask) + alloc_sz > q.bytes) {
                    cand = (cand + q.bytes - 1u) & ~bmask;
                }

                // Formal safety margin: keep unread + current-batch bytes <= bytes/2 (>= 2 MiB
                // behind read_index before any ring byte is reused; else safe host fallback).
                const uint64_t half_ring = q.bytes >> 1;
                if (queue_saturated) {
                    ++q.n_skipped_ring;
                    continue;
                }
                if (have_oldest) {
                    const uint64_t oldest_pos = q.pkt_byte_pos[rptr & qmask];
                    if ((cand + alloc_sz) - oldest_pos > half_ring) {
                        ++q.n_skipped_ring;
                        continue;
                    }
                }
                if ((cand + alloc_sz) - q.pkt_byte_pos[from & qmask] > half_ring) {
                    ++q.n_skipped_ring;
                    continue;
                }

                const uint32_t off = static_cast<uint32_t>(cand & bmask);
                q.cursor = cand + alloc_sz;
                q.filled_at[at & qmask]  = at + 1u;
                q.filled_off[at & qmask] = off;

                __m128i* dst = reinterpret_cast<__m128i*>(q.cpu + off);
                const __m128i* src = reinterpret_cast<const __m128i*>(ka);
                const uint32_t nvec = (k->args + 15u) / 16u;
                for (uint32_t j = 0; j < nvec; ++j) {
                    _mm_stream_si128(dst + j, _mm_loadu_si128(src + j));
                }
                any_copied = true;
            }
            if (c.want_stats) q.copy_ns += (now_ns() - t_cp0);
        }

        if (any_copied) {
            const uint64_t t_hdp0 = c.want_stats ? now_ns() : 0;
            _mm_sfence();
            *reinterpret_cast<volatile uint32_t*>(s.hdp.HDP_MEM_FLUSH_CNTL) = 1u;
            (void)*reinterpret_cast<volatile uint32_t*>(s.hdp.HDP_MEM_FLUSH_CNTL);
            ++q.n_hdp_flushes;
            if (c.want_stats) q.hdp_ns += (now_ns() - t_hdp0);
        }

        // Pass 2: redirect only Pass-1 copied packets + code-prefetch stubs + stats.
        const uint64_t t_p20 = c.want_stats ? now_ns() : 0;
        for (uint64_t at = from; at <= uv; ++at) {
            auto* p = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(q.q->base_address) + (at & qmask);
            const uint16_t hdr = __atomic_load_n(&p->header, __ATOMIC_ACQUIRE);
            if ((hdr & 0xffu) != HSA_PACKET_TYPE_KERNEL_DISPATCH) {
                if (c.want_stats) ++q.n_non_dispatch;
                continue;
            }
            const Kernel* k = find_kernel_locked(p);
            if (!k) {
                if (c.want_stats) ++q.n_unknown_kernel;
                continue;
            }

            ++local_dispatches;
            if (c.want_stats) {
                ++q.n_all;
                q.sum_karg_bytes += k->args;
                if (k->args > q.max_karg_bytes) q.max_karg_bytes = k->args;
                void* const orig_ka = p->kernarg_address;
                if (!orig_ka) {
                    ++q.n_skipped_null;
                } else if (is_kernarg_in_vram(orig_ka, q.last_slab)) {
                    ++q.n_already_vram;
                } else {
                    ++q.n_host_karg;
                    if ((reinterpret_cast<uintptr_t>(orig_ka) & 15u) != 0) ++q.n_skipped_align;
                    else if (k->args == 0 || k->args > MAX_KARG) ++q.n_skipped_size;
                }
            }

            if (c.want_karg && q.cpu && q.filled_at && q.filled_at[at & qmask] == at + 1u) {
                p->kernarg_address = q.gpu + q.filled_off[at & qmask];
                ++q.n_vram;
            }
            if (c.want_code && k->stub) {
                p->kernel_object = k->stub + KD;
                ++q.n_stub;
            }
        }
        if (c.want_stats) q.pass2_ns += (now_ns() - t_p20);

        std::atomic_thread_fence(std::memory_order_release);
        q.next = uv + 1u;

        if (c.want_stats && local_dispatches > 0) {
            const uint64_t gtotal = s.global_dispatches.fetch_add(local_dispatches, std::memory_order_relaxed) + local_dispatches;
            uint64_t target = s.next_periodic_log.load(std::memory_order_relaxed);
            if (gtotal >= target) {
                const uint64_t next_t = (target < 10000) ? 10000 : ((target < 50000) ? 50000 : (target + 50000));
                if (s.next_periodic_log.compare_exchange_strong(target, next_t, std::memory_order_relaxed)) {
                    qlk.unlock();
                    elk.unlock();
                    print_stats_summary("live", false);
                    return;
                }
            }
        }
        return;
    }
}

}  // namespace

namespace strata::platform {

int gfx906_launch_vram_mode() {
    const Config& c = cfg();
    return (c.want_karg ? 1 : 0) | (c.want_code ? 2 : 0);
}

}  // namespace strata::platform

#define STRATA_R23_EXPORT extern "C" __attribute__((visibility("default")))

STRATA_R23_EXPORT hsa_status_t hsa_queue_create(
    hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
    void (*callback)(hsa_status_t status, hsa_queue_t* source, void* data),
    void* data, uint32_t private_segment_size, uint32_t group_segment_size,
    hsa_queue_t** queue) {
    static const auto f = real_sym<decltype(&hsa_queue_create)>("hsa_queue_create");
    const hsa_status_t r = f(agent, size, type, callback, data, private_segment_size, group_segment_size, queue);
    const Config& c = cfg();
    if (c.active && r == HSA_STATUS_SUCCESS && queue && *queue) {
        HookGuard hg;
        if (!hg) return r;
        State& s = st();
        if (!ensure_target() || s.gpu.handle != agent.handle) return r;
        log_banner_once();
        ensure_atexit();

        const uint32_t qsz = (*queue)->size;
        if (qsz == 0 || (qsz & (qsz - 1u)) != 0) return r;

        std::lock_guard<std::mutex> g(s.queues_mu);
        int at = -1;
        for (int i = 0; i < MAX_QUEUES; ++i) {
            if (!s.queues[i].q && (!s.queues[i].cpu || s.queues[i].q_size == qsz)) {
                at = i;
                break;
            }
        }
        if (at < 0) return r;

        Queue& x = s.queues[at];
        {
            std::lock_guard<std::mutex> qlk(x.mu);
            x.q      = *queue;
            x.q_size = qsz;
            x.next   = 0;
            x.cursor = 0;
            if (!x.cpu) x.tried = false;
            if (x.filled_at)    std::memset(x.filled_at, 0, qsz * sizeof(uint64_t));
            if (x.pkt_byte_pos) std::memset(x.pkt_byte_pos, 0, qsz * sizeof(uint64_t));
            if (c.want_karg && c.want_eager && !x.tried) {
                alloc_window_locked(x);
            }
            __atomic_store_n(&x.bell, (*queue)->doorbell_signal.handle, __ATOMIC_RELEASE);
        }
        if (at >= s.n_queues.load(std::memory_order_relaxed)) {
            s.n_queues.store(at + 1, std::memory_order_release);
        }
        s.n_queues_created.fetch_add(1, std::memory_order_relaxed);
        if (c.want_stats) {
            std::fprintf(stderr,
                         "strata gfx906 r23: tracked queue[%d] q=%p size=%u type=%u bell=0x%" PRIx64 "\n",
                         at, static_cast<void*>(*queue), qsz, static_cast<unsigned>(type),
                         static_cast<uint64_t>((*queue)->doorbell_signal.handle));
            std::fflush(stderr);
        }
    }
    return r;
}

STRATA_R23_EXPORT hsa_status_t hsa_queue_destroy(hsa_queue_t* queue) {
    static const auto f = real_sym<decltype(&hsa_queue_destroy)>("hsa_queue_destroy");
    if (cfg().active && queue) {
        HookGuard hg;
        if (hg) {
            State& s = st();
            std::lock_guard<std::mutex> g(s.queues_mu);
            const int nq = s.n_queues.load(std::memory_order_relaxed);
            for (int i = 0; i < nq; ++i) {
                std::lock_guard<std::mutex> qlk(s.queues[i].mu);
                if (s.queues[i].q == queue) {
                    s.queues[i].q = nullptr;
                    __atomic_store_n(&s.queues[i].bell, 0ull, __ATOMIC_RELEASE);
                }
            }
        }
    }
    return f(queue);
}

STRATA_R23_EXPORT hsa_status_t hsa_executable_destroy(hsa_executable_t executable) {
    static const auto f = real_sym<decltype(&hsa_executable_destroy)>("hsa_executable_destroy");
    if (cfg().active) {
        HookGuard hg;
        if (hg) {
            State& s = st();
            std::unique_lock<std::shared_mutex> elk(s.exec_mu);
            for (auto it = s.kernels.begin(); it != s.kernels.end();) {
                if (it->second.owner == executable.handle) it = s.kernels.erase(it);
                else ++it;
            }
        }
    }
    return f(executable);
}

STRATA_R23_EXPORT hsa_status_t hsa_executable_freeze(hsa_executable_t executable, const char* options) {
    static const auto f = real_sym<decltype(&hsa_executable_freeze)>("hsa_executable_freeze");
    const hsa_status_t r = f(executable, options);
    if (cfg().active && r == HSA_STATUS_SUCCESS) {
        HookGuard hg;
        if (hg) on_executable_frozen(executable);
    }
    return r;
}

STRATA_R23_EXPORT void hsa_signal_store_screlease(hsa_signal_t signal, hsa_signal_value_t value) {
    static const auto f = real_sym<decltype(&hsa_signal_store_screlease)>("hsa_signal_store_screlease");
    if (cfg().active) {
        HookGuard hg;
        if (hg) on_doorbell(signal, value, DB_SCREL);
    }
    f(signal, value);
}

STRATA_R23_EXPORT void hsa_signal_store_relaxed(hsa_signal_t signal, hsa_signal_value_t value) {
    static const auto f = real_sym<decltype(&hsa_signal_store_relaxed)>("hsa_signal_store_relaxed");
    if (cfg().active) {
        HookGuard hg;
        if (hg) on_doorbell(signal, value, DB_RELX);
    }
    f(signal, value);
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
STRATA_R23_EXPORT void hsa_signal_store_release(hsa_signal_t signal, hsa_signal_value_t value) {
    static const auto f = real_sym<decltype(&hsa_signal_store_release)>("hsa_signal_store_release");
    if (cfg().active) {
        HookGuard hg;
        if (hg) on_doorbell(signal, value, DB_REL);
    }
    f(signal, value);
}
#pragma GCC diagnostic pop

STRATA_R23_EXPORT void hsa_signal_silent_store_relaxed(hsa_signal_t signal, hsa_signal_value_t value) {
    static const auto f = real_sym<decltype(&hsa_signal_silent_store_relaxed)>("hsa_signal_silent_store_relaxed");
    if (cfg().active) {
        HookGuard hg;
        if (hg) on_doorbell(signal, value, DB_SIL_RELX);
    }
    f(signal, value);
}

STRATA_R23_EXPORT void hsa_signal_silent_store_screlease(hsa_signal_t signal, hsa_signal_value_t value) {
    static const auto f = real_sym<decltype(&hsa_signal_silent_store_screlease)>("hsa_signal_silent_store_screlease");
    if (cfg().active) {
        HookGuard hg;
        if (hg) on_doorbell(signal, value, DB_SIL_SCREL);
    }
    f(signal, value);
}

#endif  // defined(STRATA_HIP_GFX906) && defined(STRATA_GFX906_R23) && defined(__linux__) && defined(__x86_64__)
