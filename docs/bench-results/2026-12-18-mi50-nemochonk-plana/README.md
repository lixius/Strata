# NemoChonk-Nano-95B MI50 (`gfx906`) — Plan A Precision Upgrade Archive (`2026-12-18`)

Raw measured artifacts for the Plan A precision upgrades evaluated on AMD Instinct MI50 32 GiB HBM2 (`gfx906`) + Intel Xeon E5-2673 v4 (20C/40T, 123.4 GiB DDR4) inside `strata714` (ROCm 7.14):

- [`elf_audit.json`](elf_audit.json): Strict `gfx906` AMDHSA ELF audit across all **566 / 566 kernels** in `strata-nemochonk`, `nc_gdp_dense_test`, and `nc_dsa_moe_test` — **566/566 PASS (`0 B` VGPR/SGPR spill, `0 B` private scratch, max VGPR=82, max SGPR=88, max LDS=37,012 B)**.
- [`oracle_ablation.txt`](oracle_ablation.txt): Confounder-free fixed-VRAM (`--vram-experts-gib 18`) 6-way real-weight Oracle ablation against `/work/nemochonk-dev/oracle/real_golden.bin`, 256/256 greedy speculative bit-exactness (`--spec 0` vs `--spec 3 --draft-conf 0`), and `STRATA_VERIFY_PROFILE=1` stage breakdown.
- [`bench_baseline_prod.json`](bench_baseline_prod.json): Isolated `:8089` (`CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0`, clean `EXPERT_PROFILE=""`) baseline (`strata-nemochonk.last_good` + Q8_0 pack).
- [`bench_plana_u8_basepack.json`](bench_plana_u8_basepack.json): Isolated `:8089` benchmark for Step 2 (`U8+F32d` `ClampedReLU2` + MoE FP32 latent scale + clamped FP16 KV + unified 2-way AVX2) on the existing Q8_0 pack (`+0 B` VRAM, **+3.9% greedy / +8.2% daily faster** with 4/4 top-1 Oracle match).
- [`bench_plana_fp16kv.json`](bench_plana_fp16kv.json): Isolated `:8089` benchmark for full Plan A pack (`BF16 lm_head` + `BF16 idx.wq_b` + `U8+F32d` + clamped FP16 KV `STRATA_NC_DSA_KV_BF16=0`) — **highest Oracle precision (4/4 top-1 exact match)**.
- [`bench_plana_bf16kv.json`](bench_plana_bf16kv.json): Isolated `:8089` benchmark for full Plan A pack with opt-in native BF16 KV (`STRATA_NC_DSA_KV_BF16=1`, exact official `3.4e38` dynamic range, distinct `KV_BF16_V1` SSD cache fingerprint).

Full analysis report: [`docs/MI50_NEMOCHONK_95B.md`](../../MI50_NEMOCHONK_95B.md).
