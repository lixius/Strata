# NemoChonk-Nano-95B MI50 (`gfx906`) Benchmark Archive (`2026-12-18`)

Raw measured artifacts captured on AMD Instinct MI50 32 GiB HBM2 (`gfx906`) + Intel Xeon E5-2673 v4 (20C/40T, 123.4 GiB DDR4) inside `strata714` (ROCm 7.14):

- [`elf_audit.json`](elf_audit.json): Strict `gfx906` AMDHSA ELF audit across all 470 kernels in `strata-nemochonk` (237), `nc_gdp_dense_test` (191), and `nc_dsa_moe_test` (42) — **470/470 PASS (`0 B` VGPR/SGPR spill, `0 B` private scratch)**.
- [`oracle_verify_vram.txt`](oracle_verify_vram.txt): Full-VRAM (`8,294/14,848` HBM2 slots) 40-block + 3-step MTP real-weight parity check against `/work/nemochonk-dev/oracle/real_golden.bin` (**OVERALL PASS**).
- [`profile_and_oracle.txt`](profile_and_oracle.txt): `STRATA_VERIFY_PROFILE=1` microsecond prefill/decode stage breakdown (`--bench-pp 4096 --bench-tg 128`) for `--spec 0` and `--spec 3 --draft-conf 0`.
- [`bench_solo_t1.json`](bench_solo_t1.json): Isolated `:8089` (`CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0`) HTTP benchmark for `solo` (`64K`, `T=1`, `--spec 0`).
- [`bench_mtp_spec3.json`](bench_mtp_spec3.json): Isolated `:8089` paired HTTP benchmark for `mtp` (`64K`, `--spec 3 --draft-conf 0.0`).
- [`bench_paired_summary.json`](bench_paired_summary.json): Combined paired A/B JSON (`solo` vs `mtp`).
- [`bench_prod_256k_conf25.json`](bench_prod_256k_conf25.json): Isolated `:8089` HTTP benchmark for `prod` (`256K` streaming FP16 KV, `64K` resident, `--spec 3 --draft-conf 0.25`).
- [`live_8082_verify.json`](live_8082_verify.json): Live `:8082` verification of `reasoning_effort` (`low` / `high` / `max`) scaling and Chinese daily sampling (`temp=1.0, top_p=1.0, min_p=0.005`).

Full analysis report: [`docs/MI50_NEMOCHONK_95B.md`](../../MI50_NEMOCHONK_95B.md).
