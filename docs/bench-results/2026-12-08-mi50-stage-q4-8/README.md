# 2026-12-08 MI50 (`gfx906`) Stage Q4-8 & MTP-1207 Benchmark Archive

This directory archives the paired HTTP benchmark scripts, JSON results, and trimmed engine logs from the 2026-12-08 MI50 (`gfx906`, `Qwen4-35B-A3B UD-Q5_K_XL`, `q5-p2-512k`, `P=1` isolated on `:8089`, `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0`) tuning round covering commits `c4f47d6ca` → `80efe5201`.

## Benchmark Scripts
- `bench_mtp1207_vs_df2.py`: 7-scenario mixed HTTP suite (short Python code greedy, JSON/diff edit greedy, thinking math greedy, Chinese prose `temp=0.7`, 30K Agent T1 `temp=0.6`, 30K prefix-reuse T2 `temp=0.6`, 30K greedy T3).
- `bench_temp1_ab.py`: 7-scenario fixed-seed (`seed=42/123`) `temp=1.0 / 0.6` ablation suite (short + 19K long context).
- `bench_16x_t1.py`: 24-request (`12` diverse prompts × `2` fixed seeds, `256` tokens each = `6,144` generated tokens/arm) `temp=1.0, top_p=0.95` paired regression suite.
- `bench_long8_t1.py`: 8-request (`4` long-context questions × `2` fixed seeds, `~18K` prefix reuse, `256` tokens each = `2,048` generated tokens/arm) `temp=1.0, top_p=0.95` paired suite.

## Key Result Files
1. **MTP-1207 vs DFlash2 (`bench_mtp1207_vs_df2.py`, pre-Stage Q4-8 binary)**:
   - `mtp1204_q6_s3.{json,engine.log}`: 7-case agg `148.08 tok/s` (greedy-4 `169.53 tok/s`)
   - `mtp1207_q6_s4.{json,engine.log}`: 7-case agg `175.93 tok/s` (**+18.8%** vs MTP-1204; greedy-4 `195.35 tok/s`)
   - `mtp1207_q4_s4.{json,engine.log}`: 7-case agg `169.02 tok/s` (greedy-4 `193.66 tok/s`)
   - `df2_patched_s8.{json,engine.log}`: 7-case agg `195.06 tok/s` (**+10.9%** vs MTP-1207 Q6; greedy-4 `219.56 tok/s`)
2. **Stage Q4-8 7-Scenario Paired HTTP A/B (`faa648c30` vs `strata.pre20261208.bak`)**:
   - `df2_pre_q4_8_paired.{json,engine.log}` vs `df2_stage_q4_8.{json,engine.log}`:
     - Greedy 4-case agg: `218.12 → 240.85 tok/s` (**+10.42%**)
     - All 7-case agg `ms/round`: `21.00 → 18.88 ms/round` (**-10.08%**)
     - 30K prefill: `1,974.2 → 1,975.4 tok/s` (zero regression)
3. **Stage Q4-8 `temp=1.0, top_p=0.95` Ablation & Split4 `v2` (`80efe5201`) Parity**:
   - 7-case ablation: `t1_pre_q4_8`, `t1_all3_off`, `t1_sh9_off`, `t1_soa64_off`, `t1_q4_8_split4_off`, `t1_q4_8_split4_on` (`ms/round` monotonically `18.01 → 17.87 → 17.38 / 16.92 → 16.58 → 16.39 ms`, `-9.02%`).
   - 24-request short `temp=1.0` (`6,144` tok/arm): `t1_24_pre.engine.log` (`147.07 tok/s`), `t1_24_s4off.engine.log` (`150.54 tok/s`), `t1_24_s4on.engine.log` (`154.70 tok/s`, `9/24` exact match vs `s4off`), **`t1_24_s4on_v2.engine.log` (`152.63 tok/s`, `+3.78%` vs `pre`, `+1.39%` vs `s4off`, `15.39 ms/round` `-6.66%`, `24/24` exact accepted-count parity `3529/6318 == 3529/6318` vs `s4off`)**.
   - 8-request 18K long-context `temp=1.0` (`2,048` tok/arm): `t1_long8_pre.engine.log` (`146.00 tok/s`, `62.07%` acc) → **`t1_long8_v2.engine.log` (`161.13 tok/s`, `+10.36%`, `62.70%` acc)**.
   - Combined 32-request `temp=1.0` (`8,192` tok/arm): **`146.80 → 154.67 tok/s (+5.36%)`**.

See `docs/MI50_QWEN4_35B.md` (Section 3.4 & Section 8) for full ELF audits, micro-profiles, pitfall analysis, and reproduction SOP.
