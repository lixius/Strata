#pragma once

namespace strata::platform {

// Returns the active MI50 (gfx906) R23 launch-acceleration bitmask:
//   bit 0 (1): VRAM kernarg byte-ring enabled (STRATA_GFX906_R23_KARG=1)
//   bit 1 (2): L2 code-prefetch stubs enabled (STRATA_GFX906_R23_CODE=1)
// Always returns 0 on non-gfx906, non-Linux/x86-64 builds, or under STRATA_BIT_EXACT=1.
// Calling this once from main() anchors gfx906_launch_vram.o in the executable link.
#if defined(STRATA_HIP_GFX906) && defined(STRATA_GFX906_R23) && defined(__linux__) && defined(__x86_64__)
int gfx906_launch_vram_mode();
#else
inline int gfx906_launch_vram_mode() { return 0; }
#endif

}  // namespace strata::platform
