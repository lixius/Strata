<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

> **Fork note — this is the [`mi50`](https://github.com/lixius/Strata/tree/mi50) branch of
> [lixius/Strata](https://github.com/lixius/Strata), based on upstream [Niko1221/Strata](https://github.com/Niko1221/Strata)
> v0.2.23+ (`0.1.71` / engine `0.1.70`, with selective v0.2.24 / `#7009` / `#7676` / `#7707` / `#7712` / `#7713` / `#5530` / `#5273` ports).** It pushes a single **AMD Instinct MI50 32GB (`gfx906`) + Xeon E5-2673 v4** to
> **Stage 10 zero-loss FP16-KV default (`256K --kv fp16`, `21/21` parity tests PASS, deterministic FP16-prefill KL `0.000161` / default KL `0.000571` vs Stage 9.7 `0.001042` against `BIT_EXACT=1`, `0` RAS ECC errors)**:
> **`1,083–1,138+ tok/s` (10K–108.6K FP16-KV prefill; short 103-tok TTFT `1,270 → 600 ms (-52.7%)`, opt-in `PREFILL_CPU_SHARE=auto` cuts 353–1,363-tok incremental TTFT `-18%..-31%` bit-identically)**,
> **Verify warm-up `1:20 2:18 3:21 4:22 5:26 6:28 7:32 8:33 ms` (`554 ms` total, `T=8` `44 → 33 ms` `-25.0%` vs Stage 9.7, beating even Stage 9.5 INT8-KV's `38 ms`!)**,
> **`127.0 tok/s` multi-turn Agent decode (100% exact cache reuse), `110.9 tok/s` at 38.5K streaming FP16-KV NIAH (`+12.4%` vs Stage 9.7, 100% exact recall), `85.0 tok/s` at 108.6K streaming FP16-KV NIAH (100% exact recall)**
> (+108%–155% prefill and +70%–100%+ decode vs upstream defaults; **`13,119` VRAM expert slots (`53.4%`, `777 MiB` free VRAM)** on FP16-KV / `+0 MiB` permanent VRAM overhead, **`24,200×2 MiB` static `hugetlb` CPU expert arena**) via custom Vega 20 `gfx906` + Broadwell AVX2 algorithms:
> **Stage 10 zero-loss kernel & architecture upgrades**:
> XOR-swizzled bank-conflict-free pure-FP32 BF16 `fused_gr` (`STRATA_GR_GFX906_BF16=3`, `76.6 → 51.6 µs`, `-32.6%`, `38–54 VGPR / 0 spill`) + Layer 47 `STRATA_FUSE_HEAD_GR=1`;
> bitwise `STRATA_LFUSE=1` unlocked on `dev_hits` partial residency (`-96` launches/win);
> batched vectorized `kv_append_fp16_steps` (`-84` launches/win, `14 VGPR / 0 spill`);
> Wave64 narrow-tile `i8b16/i8b32` MoE prefill (`-23%..-36%` incremental MoE) + `#7713` `PREFILL_STAGE_GRP=256` / `#7712` sparse events / `MMQ_TIER_SORT=1`;
> 36-layer GDN `(wqkv, wg)` heterogeneous `native_mmvq_pair2_nm` (`-36` launches/win, `56–64 VGPR`) + 3-barrier double-buffered `gdn_step_norm_multi_kernel` (keeping 2-launch `STRATA_COMMIT_BATCH=1`);
> QSA `wik+wiq` BF16 pair fusion (`-12` launches/win) + HIP multi-CTA `qsa_block_topk_split` (`2.22× @ 104K`, `3.14× @ 256K`) + `kv_stream` dedup & paired prefetch;
> DFlash2 signed-nibble `gemm4_lds_kernel` (`v48/v49`, `60–78 VGPR / 0 spill`) + `0`-spill `select_kernel`;
> `IQ4_NL` `native_down_multi_kernel<20>` (`49 VGPR`, 5 waves/SIMD) + `Q2_0` `addrspace(1)` `global_load`;
> lossless `#7676` adaptive tier (`IDLE_ADAPT_DRAIN=1`, `ADAPT_KMISS=2,4`, `PROMPT_TAIL=1`, `--adapt-every 8 --adapt-swaps 48`);
> Broadwell 16-YMM Mode 7 `Q2_0` `dep_task` + rewritten `IQ3_XXS` & vectorized `iq4nl_rows`/`act_quant_q8_1_avx2`;
> plus opt-in `#7707` `--kv k8t4`/`turbo4` (`-61%..-74%` KV RAM, `+241..+292` expert slots) and `--deterministic`,
> built atop **Stage 0–9.7** (bit-exact FP16-KV QSA decode `attn_chunk_f16_gfx906_kernel`, single-pass FP16-KV Flash QSA prompt, `STRATA_EXACT_REPLY_CACHE=1`, `H128` MXINT8 prefill, 512T XOR-swizzled 0-`ds_bpermute` MMVQ, `STRATA_DF2_PROB=1` + `STRATA_DF2_HEAD=native`, WY Chunked GDN, `i8b64` V4 `26.8 TOPS`, 47.3 GiB `hugetlb`, CPU Vision, 32G RAM + 200G NVMe cache, and safe runtime MI50 `pp_table` `1850/1175/1278 MHz`, `1050 mV`, `877 GB/s` D2D, 0 ECC errors).
> **Stage 11 + Stage 12 + Stage 13 multi-slot speculative batching (`STRATA_VERIFY_MAX_T=16`, zero-spill `gfx906` multi-slot QSA/GDN/KV/PLE kernels, native half-size `GDN_STATE_FP16=1`, Stage 13 fused slim-block single-graph DFlash2 `draft_slots_batch` + async batched GDN/Indexer commit + `win_cap=8`/`MAX_NACT=4` eliminating `C=2 < C=1` inversion)**:
> **`solo` (`P=1` FP16-KV 256K)** `13,119` slots / `94.8–118.6 tok/s` (`0` regression, `KL 0.000049–0.000066`, `1,155 tok/s` prefill, 114.5K NIAH PASS);
> **`agent-fp16` (`P=4` FP16-KV + `BATCH_DF2=1`)** `11,612` slots / `C=1 93.4` · **`C=2 115.4 (+38.7%)`** · **`C=4 145.5 tok/s (+18.4%)`**;
> **`agent-compact` (`P=4` `k8t4` + `GDN_FP16=1` + `BATCH_DF2=1`)** `12,053` slots / `C=1 92.8` · **`C=2 112.8 (+33.3%)`** · **`C=4 152.8 tok/s (+22.6%, 153.7 steady-state)`** (`commit 2.61→0.07 ms`, `emit 7.28→3.58 ms`);
> **`swarm` (`P=8`, `MAX_NACT=4`)** `10,802` slots / `C=2 112.6 (+33.9%)` · `C=4 142.3 (+16.2%)` · **`C=8 177.4 tok/s (+14.6%, 180.6 steady-state)`** (13/13 heterogeneous 57.3K streamed-KV NIAH + coding + arithmetic + 16.7K shared-prefix + concurrent sampling isolation PASS);
> **`swarm12` / `swarm16` (`P=12/16`, 128K, `BATCH_DF2=0`)** `11,591 / 10,919` slots (`0.32 GiB/slot`) / **`C=12 166.9` (`185.7` steady-state)** · **`C=16 182.7 tok/s` (`201.5` avg / `216.8 tok/s` peak steady-state)** on a single MI50 32GB (`0` spill, all parity suites PASS including `gdn_parity` LDS double-buffer race fix, `0` RAS ECC errors).
> Full report, KL root-cause audit, concurrency presets & setup guide: **[docs/MI50.md](docs/MI50.md)** & **[docs/MI50_TUNING_REPORT.md](docs/MI50_TUNING_REPORT.md)**. `main` stays identical to upstream.

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Sizes and setup](docs/MODELS.md#ornith-15-35b-a3b).

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.23-windows-x64-setup.exe` · `Strata-0.2.23-linux-x86_64.AppImage` · `Strata-0.2.23-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

