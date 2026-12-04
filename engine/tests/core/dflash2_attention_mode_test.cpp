#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/kernels/dflash2_mask.hpp"

#include <cstdio>

int main() {
    using strata::core::dflash2_causal_attention;
    using strata::kernels::df2_block_key_visible;
    if (dflash2_causal_attention("", "flash_next") ||
        !dflash2_causal_attention("", "q4_lite") ||
        !dflash2_causal_attention("causal", "flash_next") ||
        dflash2_causal_attention("noncausal", "q4_lite") ||
        dflash2_causal_attention("invalid", "flash_next") ||
        !dflash2_causal_attention("invalid", "q4_lite")) return 1;
    for (int row = 0; row < 8; ++row) {
        for (int key = 0; key < 8; ++key) {
            if (!df2_block_key_visible(false, row, key) ||
                df2_block_key_visible(true, row, key) != (key <= row)) return 2;
        }
    }
    std::printf("dflash2_attention_mode_test PASS\n");
    return 0;
}
