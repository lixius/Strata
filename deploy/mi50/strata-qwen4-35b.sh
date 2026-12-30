#!/usr/bin/env bash
# =============================================================================
#  strata-qwen4-35b.sh — AMD Instinct MI50 (gfx906) Qwen4-35B-A3B 生产级部署脚本
#  支持 UD-Q6_K_XL / UD-Q5_K_XL / UD-Q4_K_XL 全显存常驻 + Engram 内存常驻 (--ple-io ram)
#  完整启用 Stage Q4-0 ~ Q4-13 全部 gfx906 专核（连续 Dense+HC VRAM Slab 省 572 MiB 显存、纯 FP32 Q8_0 HCF / 64-row SoA HC、
#  SoA64 宽稠密 Q8_0 + out-proj Split-K、Split-K Wave64 BF16 Router + O(1) Bitmask Plan、
#  i8b64 V4 K-quant + 0-spill 融合 HC Prefill（免 dead mixed/xn16 + 16-bit DF2 Tap + PLE 异步预传）+ 0-spill GDN Chunk Scan + blk.39 末层早退、
#  0-spill K-quant + SH9、0-spill Wave64 DPP QSA Scorer + 0-ULP 融合 QSA Decode Q/KV Post & Gated Merge+Q8_1、
#  原位 Split-Nibble Q8_0 词表头 + DFlash2 Q4_0 SoA64 + FP16 Ring 64-key Attn + Block Verification + Solo Suffix Defer）
#
#  用法:
#    ./strata-qwen4-35b.sh --preset q5-prod -d                   # 线上生产固定档 (默认 MODEL=sc117: SC117/Qwen4-35B-A3B-abliterated UD-Q5_K_XL + q5-p2-512k + 0.0.0.0:8082 + 36G/8G/1024 会话缓存)
#    ./strata-qwen4-35b.sh --preset q5-prod-i8 -d                # 生产 INT8 KV 评估档 (P=2×512K INT8 KV + 96K 驻显存窗, ~10.3 GiB 锁页内存, 独立 -kv-int8 SSD 分桶)
#    ./strata-qwen4-35b.sh --preset q6-512k -d                   # UD-Q6_K_XL 单路最高精度档 (P=1×512K FP16 + 96K 零缺页驻显存窗, 40层全Q6_K专家100%驻显存, 余1,557 MiB, 复用现有Engram)
#    ./strata-qwen4-35b.sh --preset q6-p2-512k -d                # UD-Q6_K_XL 双路并发最高精度档 (Stage Q4-20 解锁: P=2×512K FP16 + 48K/路零缺页驻显存窗, 40层全Q6_K专家100%驻显存, 余1,271 MiB, 仅20 GiB锁页内存)
#    ./strata-qwen4-35b.sh --preset q6-512k-i8 -d                # UD-Q6_K_XL 单路超长上下文档 (P=1×512K INT8 KV + 192K 零缺页驻显存窗, 余1,491 MiB, 仅5.16 GiB锁页内存, 200K 99.64%命中)
#    ./strata-qwen4-35b.sh --preset q5-prod --model huihui -d    # 线上切回 Huihui abliterated UD-Q5_K_XL (沿用独立 SSD 会话缓存)
#    ./strata-qwen4-35b.sh --preset q5-prod --model official -d  # 线上切回原版 unsloth/Qwen4-35B-A3B-GGUF UD-Q5_K_XL (自动沿用原模型独立 SSD 会话缓存)
#    ./strata-qwen4-35b.sh --preset q5-512k --model sc117 -d     # 任意 q5-* 档均默认 sc117，支持 --model sc117|abliterated|huihui|official 或 MODEL=...
#    ./strata-qwen4-35b.sh                          # 前台启动默认档 (q5-mtp: UD-Q5_K_XL + DFlash2/MTP, 64K FP16 KV)
#    ./strata-qwen4-35b.sh -d                       # 后台启动并等待 /health 就绪
#    ./strata-qwen4-35b.sh --preset q5-256k -d      # UD-Q5_K_XL + DFlash2 256K 零损 FP16 KV 流式档 (48K 驻显存 + 5 GiB 锁页内存)
#    ./strata-qwen4-35b.sh --preset q5-512k -d      # UD-Q5_K_XL + DFlash2 512K 零损 FP16 KV 流式档 (48K 驻显存 + 10 GiB 锁页内存)
#    ./strata-qwen4-35b.sh --preset q5-1m -d        # UD-Q5_K_XL + DFlash2 1M 原生满上下文零损 FP16 KV 流式档 (48K 驻显存 + 20 GiB 锁页内存)
#    ./strata-qwen4-35b.sh --preset q4-mtp -d       # UD-Q4_K_XL + DFlash2/MTP 极速单路档 (余 >7.4 GiB 显存)
#    ./strata-qwen4-35b.sh --preset q5-solo -d      # UD-Q5_K_XL 纯单路零投机档 (余 5.0 GiB 显存, 可扩 128K FP16)
#    ./strata-qwen4-35b.sh --preset q5-p2 -d        # UD-Q5_K_XL 2路并发零损 FP16 + 批量 DFlash2 档 (64K/路, 单对话 231-298 零损, 双路 181-194 聚合)
#    ./strata-qwen4-35b.sh --preset q5-p2-512k -d   # UD-Q5_K_XL 2路×512K(合计1M)零损 FP16 流式 + 批量 DFlash2 档 (单对话 227-295, 双路 168 聚合, 20 GiB 锁页)
#    ./strata-qwen4-35b.sh --preset q4-p4 -d        # UD-Q4_K_XL 4路并发零损 FP16 + 批量 DFlash2 档 (~220-236 tok/s 聚合)
#    ./strata-qwen4-35b.sh --preset q5-p4 -d        # UD-Q5_K_XL 4路并发高精度 K8T4 + 批量 DFlash2 档 (单对话 246, 四路 217-230 聚合)
#    ./strata-qwen4-35b.sh --preset q4-p8 -d        # UD-Q4_K_XL 8路并发吞吐档 (~242-258 tok/s 聚合)
#    ./strata-qwen4-35b.sh -H 0.0.0.0 -p 8082 -d    # 局域网监听（推荐设 API_KEY）
#    ./strata-qwen4-35b.sh stop | restart | status | logs [engine] | build
#
#  常用环境变量覆盖:
#    PRESET=q5-prod|q5-prod-i8|q6-512k|q6-p2-512k|q6-512k-i8|q5-mtp|q5-256k|q5-512k|q5-1m|q4-mtp|q5-solo|q4-solo|q5-p2|q5-p2-512k|q4-p4|q5-p4|q4-p8
#    MODEL=sc117|huihui|official (也可传 --model sc117|abliterated|huihui|official; 所有 q5-*/q6-* 预设默认 sc117, q4-* 默认 official;
#                                 sc117/huihui 均复用现有逐字节一致的 BF16/Q8_0 Engram/分片2/MTP/DFlash2/Vision, 仅切换分片1与独立 pack/SSD缓存目录)
#    CTX=65536|262144|524288|1048576  KV_TYPE=fp16|int8|k8t4  KV_RESIDENT=0|49152 (0=全显存, >0=流式KV驻显存窗; Stage Q4-13 Dense Slab 省 572 MiB 后 P=2 默认升级至 49152/48K)
#    DRAFTING=auto|dflash2|mtp|dual|off (auto 在单路与 P=2/4 档优先启用 DFlash2 q4_0-selq4, 缺失时单路回退 MTP / 多路回退 off;
#                                        dual/learn 启动引擎原生 --draft auto 双驻 DFlash2+MTP 并在推理中按请求类型 Bandit 自动切换, 仅支持单路 P=1)
#    DRAFT_RULE=learn|df2|mtp (DRAFTING=dual 下的默认路由规则, 默认 learn; 单请求也可传 draft=mtp|dflash2)  DRAFT_MTP_SPEC=4  DRAFT_LOG=0|1
#    DF2_MODEL=auto|quantmind|blackwellboy|oceanz|radixark|dari|incoai (auto: sc117/huihui 优先 QuantMind Uncensored-Agent DFlash2，official 优先 OceanZ WiSE-FT 524K，缺失时依次回退 OceanZ -> RadixArk)
#    DF2_SEL_Q4=1|0 (默认 1 使用省 174 MiB 显存的 Q4_0 selector codebook；设为 0 时优先选用未量化 BF16 selector .q4_0.pack，长上下文代码/Agent 更强但多占 174 MiB)
#    DF2_PACK_CTR=/work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-quantmind_unc_agent.q4_0-selq4.pack (显式指定时优先覆盖 DF2_MODEL)
#    DF2_VOCAB_CTR=/work/Strata-data/dflash2/qwen4_vocab_144k.bin (仅 DF2_HEAD=pruned 时生效)
#    DRAFT_CONF=0.30  DF2_MIN_T=2  DF2_LOOKUP_SKIP=8  DF2_SHADOW_SKIP=8  DF2_ATTN_MODE=causal|noncausal  DF2_PROB=1  DF2_PROB_DT=0.75  DF2_BLOCK_VERIFY=1  DF2_HEAD=native|pruned (默认 native 全量 248K SoA 零漏词最优)
#    DF2_BYPASS=1 (推理中无损 EWMA 自动旁路: DFlash2 <-> 纯 T=1 切换, 高熵散文跳过草稿以 T=1 满速解码并定期探针恢复)  DF2_LOG_MIB=512 (DFlash2 环日志内存预算)
#    SPEC=8 (DFlash2/dual 默认 8, MTP-1207 默认 4)  SPEC_COST=0|1 (MTP/dual 默认 1)  SPEC_PROB=0|1 (MTP/dual 默认 1, 非贪心无损采样)  SPEC_MIN_P=""  MTP_Q4=""  HC_Q8_MODE=4|1|2
#    VISION=cpu|off (默认 cpu: 0 显存占用, 需存在 mmproj-Qwen4-35B-A3B-BF16.gguf 与 strata-vision)  VISION_THREADS=18  VISION_MAX_TOKENS=1024
#    PLE_MODE=auto|q8|bf16|shard2 (默认 auto 走 PLE_Q8 逻辑; 设为 bf16 自动选用 40.96 GB 无损 BF16 Engram、独立 SSD 分桶并默认 CONV_CACHE_MIB=24576)
#    PLE_Q8=auto|1|0 (PLE_MODE=auto 时生效: 存在 Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-PLE-Q8_0.gguf 时自动启用 8-bit Q8_0 Engram 表, 0 额外显存)
#    POOL_WORKERS=2  AUX_CPUS=3-19,23-39 (35B 专家全在显存, 留核 0 给 host、1-2 给兜底池, 其余 17 核全放给 staging/ROCm/PLE/checkpoint)
#    EXPERT_RAM_MODE=resident|mmap|arena (默认 resident: --resident-experts 仅锁 prefill 借槽区 ~9.8 GiB, 长提示词满速且比全量 arena 省 ~12.6 GiB; mmap 不锁专家最省内存; arena 全量锁 22.5 GiB)
#    NR_HUGEPAGES=auto|keep|<N> (默认 auto: 35B 全显存专家无需静态大页, 自动归零为 0 以释放宿主机内存; 设 keep 跳过调整)
#    RAM+SSD 两级会话缓存 (默认全档接入统一跨模型 200 GiB 全局 LRU 共享池, 模型分桶互不干扰):
#      CONV_CACHE_MIB=49152  CONV_CACHE_SLOTS=64  CONV_SPILL_MIB=204800  CONV_SPILL_PERSIST=1
#      CONV_SPILL_POOL_ROOT=/work/Strata-data/conversation-spill-pool  CONV_SPILL_SHARED_POOL=1
#      CONV_SPILL_DIR=<pool_root>/qwen4-<model>-<quant>  EXACT_REPLY_CACHE=1  RESTORE_REASONING=1 (#10018 客户端剥离 reasoning_content 时自动回补以命中 KV/精确复原缓存)  STRATA_HIP_CONV_BOUNCE=1 (#10402 ROCm 7.x 2 MiB 锁页中转防 SDMA1 页错误)
#      CONV_CACHE_MIN_FREE_MIB=""  CONV_CACHE_MIN_TOKENS=""
#    REASONING_CLOSE_RETRY=1 (#1053: 未闭合 </think> 吐 EOS 时自动补 </think> 续写答案)  DEFAULT_TEMP="" (留空沿用 qwen4exp 模型卡默认采样; 可设 0.6 等)
#    PA_FAST=auto|0|1 (Stage Q4-21 Pillar 1B: INT8 KV 预设默认 1 启用 4-blk/CU i8_v2, 200K qsa attn -40%, 9/9 NIAH; FP16 预设默认 0)
#    TURBO_PREFILL=0|1|moe|max (也可传 --turbo-prefill[=1|moe|max]; Stage Q4-21 Pillar 2 可选 opt-in FWHT-64 + sdot8 W4A4 预填充, 默认 0 全无损/+0 B VRAM;
#                               1/blk32 均衡极速 9/9 NIAH & PPL 1.031, moe 仅加速 MoE, max/blk256 极速 3,200+ tok/s 9/9 NIAH; 解码全程 100% 无损)
#    HOST=127.0.0.1  PORT=8082  API_KEY=""  CTR_NAME=strata714
#    WORK_ROOT=$HOME/mi50-rocm  REPO_CTR=/work/Strata-mi50-q4  BUILD_DIR=$REPO_CTR/build-q4lite-mi50
# =============================================================================
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-$HOME/mi50-rocm}"
CTR_NAME="${CTR_NAME:-strata714}"
REPO_CTR="${REPO_CTR:-/work/Strata-mi50-q4}"
BUILD_DIR="${BUILD_DIR:-$REPO_CTR/build-q4lite-mi50}"
VENV_PY="${VENV_PY:-/work/Strata/.venv-714/bin/python}"

PRESET="${PRESET:-q5-mtp}"
MODEL_SET=0; [[ -n "${MODEL:-}" ]] && MODEL_SET=1
MODEL="${MODEL:-}"
HOST_SET=0; [[ -n "${HOST:-}" ]] && HOST_SET=1
PORT_SET=0; [[ -n "${PORT:-}" ]] && PORT_SET=1
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8082}"
API_KEY="${API_KEY:-}"
DAEMON=0
ACTION="start"
LOG_KIND="server"

# Pre-parse flags
while [[ $# -gt 0 ]]; do
  case "$1" in
    start|stop|status|build) ACTION="$1"; shift ;;
    restart) ACTION="start"; DAEMON=1; shift ;;
    logs) ACTION="logs"; shift; if [[ $# -gt 0 && "$1" != -* ]]; then LOG_KIND="$1"; shift; fi ;;
    --preset) PRESET="$2"; shift 2 ;;
    --preset=*) PRESET="${1#*=}"; shift ;;
    -m|--model) MODEL="$2"; MODEL_SET=1; shift 2 ;;
    --model=*) MODEL="${1#*=}"; MODEL_SET=1; shift ;;
    -H|--host) HOST="$2"; HOST_SET=1; shift 2 ;;
    -p|--port) PORT="$2"; PORT_SET=1; shift 2 ;;
    --nr-hugepages) NR_HUGEPAGES="$2"; shift 2 ;;
    --nr-hugepages=*) NR_HUGEPAGES="${1#*=}"; shift ;;
    --expert-ram-mode) EXPERT_RAM_MODE="$2"; shift 2 ;;
    --expert-ram-mode=*) EXPERT_RAM_MODE="${1#*=}"; shift ;;
    --resident-experts) EXPERT_RAM_MODE="resident"; shift ;;
    --mmap-experts) EXPERT_RAM_MODE="mmap"; shift ;;
    --no-mmap-experts) EXPERT_RAM_MODE="arena"; shift ;;
    --turbo-prefill) TURBO_PREFILL="1"; shift ;;
    --turbo-prefill=*) TURBO_PREFILL="${1#*=}"; shift ;;
    -d|--daemon) DAEMON=1; shift ;;
    -h|--help)
      awk 'NR>1{print} NR>5 && /^# ===/{exit}' "$0"
      exit 0 ;;
    *)
      echo "Unknown arg: $1 (use -h/--help for usage)" >&2
      exit 2 ;;
  esac
done

ensure_container() {
  if docker ps --format '{{.Names}}' | grep -qx "$CTR_NAME"; then
    return 0
  fi
  if docker ps -a --format '{{.Names}}' | grep -qx "$CTR_NAME"; then
    docker start "$CTR_NAME" >/dev/null
    echo "Started existing container $CTR_NAME"
    return 0
  fi
  echo "Error: Docker container '$CTR_NAME' does not exist. Run strata-714-upstream.sh once or create $CTR_NAME first." >&2
  exit 1
}
if [[ "$ACTION" == "start" || "$ACTION" == "build" ]]; then
  ensure_container
fi

# Preset defaults (overridable via environment)
QUANT_SET=0; [[ -n "${QUANT:-}" ]] && QUANT_SET=1
PARALLEL_SET=0; [[ -n "${PARALLEL:-}" ]] && PARALLEL_SET=1
KV_TYPE_SET=0; [[ -n "${KV_TYPE:-}" ]] && KV_TYPE_SET=1
KV_RESIDENT_SET=0; [[ -n "${KV_RESIDENT:-}" ]] && KV_RESIDENT_SET=1
CTX_SET=0; [[ -n "${CTX:-}" ]] && CTX_SET=1
USE_MTP_SET=0; [[ -n "${USE_MTP:-}" ]] && USE_MTP_SET=1
SPEC_SET=0; [[ -n "${SPEC:-}" ]] && SPEC_SET=1
SPEC_COST_SET=0; [[ -n "${SPEC_COST:-}" ]] && SPEC_COST_SET=1
SPEC_PROB_SET=0; [[ -n "${SPEC_PROB:-}" ]] && SPEC_PROB_SET=1
CONV_CACHE_MIB_SET=0; [[ -n "${CONV_CACHE_MIB:-}" ]] && CONV_CACHE_MIB_SET=1
CONV_CACHE_MIN_FREE_MIB_SET=0; [[ -n "${CONV_CACHE_MIN_FREE_MIB:-}" ]] && CONV_CACHE_MIN_FREE_MIB_SET=1
CONV_CACHE_MIN_TOKENS_SET=0; [[ -n "${CONV_CACHE_MIN_TOKENS:-}" ]] && CONV_CACHE_MIN_TOKENS_SET=1

case "$PRESET" in
  q5-mtp|q5|default)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q5_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=1
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=0
    [[ "$CTX_SET" == "0" ]] && CTX=65536
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=3
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    ;;
  q5-256k|256k)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q5_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=1
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=49152
    [[ "$CTX_SET" == "0" ]] && CTX=262144
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=3
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    ;;
  q5-512k|512k)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q5_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=1
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=49152
    [[ "$CTX_SET" == "0" ]] && CTX=524288
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=3
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    ;;
  q5-1m|1m)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q5_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=1
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=49152
    [[ "$CTX_SET" == "0" ]] && CTX=1048576
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=3
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    ;;
  q4-mtp|q4)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q4_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=1
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=0
    [[ "$CTX_SET" == "0" ]] && CTX=65536
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=3
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    ;;
  q5-solo)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q5_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=1
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=0
    [[ "$CTX_SET" == "0" ]] && CTX=65536
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=0
    [[ "$SPEC_SET" == "0" ]] && SPEC=4
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    ;;
  q4-solo)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q4_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=1
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=0
    [[ "$CTX_SET" == "0" ]] && CTX=65536
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=0
    [[ "$SPEC_SET" == "0" ]] && SPEC=4
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    ;;
  q5-p2)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q5_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=2
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=0
    [[ "$CTX_SET" == "0" ]] && CTX=65536
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=8
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    DF2_DEFAULT_SPEC=8
    ;;
  q5-p2-512k|p2-512k)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q5_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=2
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=49152
    [[ "$CTX_SET" == "0" ]] && CTX=524288
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=8
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    DF2_DEFAULT_SPEC=8
    ;;
  q5-prod|prod)
    [[ "$MODEL_SET" == "0" ]] && MODEL="sc117"
    [[ "$QUANT_SET" == "0" ]] && QUANT="q5_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=2
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=49152
    [[ "$CTX_SET" == "0" ]] && CTX=524288
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=8
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    DF2_DEFAULT_SPEC=8
    [[ "$HOST_SET" == "0" ]] && HOST="0.0.0.0"
    [[ "$PORT_SET" == "0" ]] && PORT="8082"
    [[ "$CONV_CACHE_MIB_SET" == "0" ]] && CONV_CACHE_MIB=36864
    [[ "$CONV_CACHE_MIN_FREE_MIB_SET" == "0" ]] && CONV_CACHE_MIN_FREE_MIB=8192
    [[ "$CONV_CACHE_MIN_TOKENS_SET" == "0" ]] && CONV_CACHE_MIN_TOKENS=1024
    ;;
  q5-prod-i8|prod-i8)
    [[ "$MODEL_SET" == "0" ]] && MODEL="sc117"
    [[ "$QUANT_SET" == "0" ]] && QUANT="q5_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=2
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="int8"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=98304
    [[ "$CTX_SET" == "0" ]] && CTX=524288
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=8
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    DF2_DEFAULT_SPEC=8
    [[ "$HOST_SET" == "0" ]] && HOST="0.0.0.0"
    [[ "$PORT_SET" == "0" ]] && PORT="8082"
    [[ "$CONV_CACHE_MIB_SET" == "0" ]] && CONV_CACHE_MIB=36864
    [[ "$CONV_CACHE_MIN_FREE_MIB_SET" == "0" ]] && CONV_CACHE_MIN_FREE_MIB=8192
    [[ "$CONV_CACHE_MIN_TOKENS_SET" == "0" ]] && CONV_CACHE_MIN_TOKENS=1024
    ;;
  q6-512k|q6)
    [[ "$MODEL_SET" == "0" ]] && MODEL="sc117"
    [[ "$QUANT_SET" == "0" ]] && QUANT="q6_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=1
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=98304
    [[ "$CTX_SET" == "0" ]] && CTX=524288
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=8
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    DF2_DEFAULT_SPEC=8
    [[ "$HOST_SET" == "0" ]] && HOST="0.0.0.0"
    [[ "$PORT_SET" == "0" ]] && PORT="8082"
    [[ "$CONV_CACHE_MIN_FREE_MIB_SET" == "0" ]] && CONV_CACHE_MIN_FREE_MIB=8192
    [[ "$CONV_CACHE_MIN_TOKENS_SET" == "0" ]] && CONV_CACHE_MIN_TOKENS=1024
    ;;
  q6-p2-512k|q6-p2)
    [[ "$MODEL_SET" == "0" ]] && MODEL="sc117"
    [[ "$QUANT_SET" == "0" ]] && QUANT="q6_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=2
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=49152
    [[ "$CTX_SET" == "0" ]] && CTX=524288
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=8
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    DF2_DEFAULT_SPEC=8
    [[ "$HOST_SET" == "0" ]] && HOST="0.0.0.0"
    [[ "$PORT_SET" == "0" ]] && PORT="8082"
    [[ "$CONV_CACHE_MIN_FREE_MIB_SET" == "0" ]] && CONV_CACHE_MIN_FREE_MIB=8192
    [[ "$CONV_CACHE_MIN_TOKENS_SET" == "0" ]] && CONV_CACHE_MIN_TOKENS=1024
    : "${STRATA_BATCH_DIRECT_SLOT:=1}"
    : "${STRATA_E12_DECODE:=2}"
    : "${STRATA_E12_DECODE_HOST_FP32:=1}"
    : "${STRATA_PF_ALIAS:=1}"
    : "${STRATA_TILECERT_QSA:=1}"
    ;;
  q6-512k-i8|q6-i8)
    [[ "$MODEL_SET" == "0" ]] && MODEL="sc117"
    [[ "$QUANT_SET" == "0" ]] && QUANT="q6_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=1
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="int8"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=196608
    [[ "$CTX_SET" == "0" ]] && CTX=524288
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=8
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    DF2_DEFAULT_SPEC=8
    [[ "$HOST_SET" == "0" ]] && HOST="0.0.0.0"
    [[ "$PORT_SET" == "0" ]] && PORT="8082"
    [[ "$CONV_CACHE_MIN_FREE_MIB_SET" == "0" ]] && CONV_CACHE_MIN_FREE_MIB=8192
    [[ "$CONV_CACHE_MIN_TOKENS_SET" == "0" ]] && CONV_CACHE_MIN_TOKENS=1024
    ;;
  q4-p4)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q4_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=4
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=0
    [[ "$CTX_SET" == "0" ]] && CTX=65536
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=8
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    DF2_DEFAULT_SPEC=8
    ;;
  q5-p4)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q5_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=4
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="k8t4"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=0
    [[ "$CTX_SET" == "0" ]] && CTX=65536
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=1
    [[ "$SPEC_SET" == "0" ]] && SPEC=8
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    DF2_DEFAULT_SPEC=8
    ;;
  q4-p8)
    [[ "$QUANT_SET" == "0" ]] && QUANT="q4_k_xl"
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=8
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="k8t4"
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=0
    [[ "$CTX_SET" == "0" ]] && CTX=65536
    [[ "$USE_MTP_SET" == "0" ]] && USE_MTP=0
    [[ "$SPEC_SET" == "0" ]] && SPEC=4
    [[ "$SPEC_COST_SET" == "0" ]] && SPEC_COST=0
    ;;
  *)
    echo "Unknown PRESET: $PRESET (valid: q5-prod, q5-prod-i8, q6-512k, q6-p2-512k, q6-512k-i8, q5-mtp, q5-256k, q5-512k, q5-1m, q4-mtp, q5-solo, q4-solo, q5-p2, q5-p2-512k, q4-p4, q5-p4, q4-p8)" >&2
    exit 1 ;;
esac

# Normalize optional model variant:
#   sc117    = SC117/Qwen4-35B-A3B-abliterated-UD-GGUF (UD-Q5_K_XL / UD-Q6_K_XL, default for q5-*/q6-*)
#   huihui   = huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF (UD-Q5_K_XL)
#   official = unsloth/Qwen4-35B-A3B-GGUF (UD-Q6_K_XL / UD-Q5_K_XL / UD-Q4_K_XL, default for q4-*)
if [[ -z "$MODEL" ]]; then
  if [[ "$QUANT" == "q5_k_xl" || "$QUANT" == "q6_k_xl" ]]; then
    MODEL="sc117"
  else
    MODEL="official"
  fi
fi
case "$MODEL" in
  sc117|abliterated|sc117-abliterated|sc117-qwen4)
    MODEL="sc117" ;;
  huihui|huihui-abliterated|huihui-qwen4)
    MODEL="huihui" ;;
  official|base|orig|original|unsloth|qwen4)
    MODEL="official" ;;
  *)
    echo "Unknown MODEL: '$MODEL' (valid: sc117|abliterated, huihui, official|base)" >&2
    exit 1 ;;
esac
if [[ "$MODEL" == "sc117" && "$QUANT" != "q5_k_xl" && "$QUANT" != "q6_k_xl" ]]; then
  echo "Error: MODEL=$MODEL only has UD-Q5_K_XL / UD-Q6_K_XL installed (preset=$PRESET uses QUANT=$QUANT; use a q5-*/q6-* preset or pass --model official)." >&2
  exit 1
fi
if [[ "$MODEL" == "huihui" && "$QUANT" != "q5_k_xl" ]]; then
  echo "Error: MODEL=$MODEL only has UD-Q5_K_XL installed (preset=$PRESET uses QUANT=$QUANT; use a q5-* preset or pass --model sc117|official)." >&2
  exit 1
fi

HC_Q8_MODE="${HC_Q8_MODE:-4}"
POOL_WORKERS="${POOL_WORKERS:-2}"
AUX_CPUS="${AUX_CPUS:-3-19,23-39}"
VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-656}"
EXPERT_PROFILE="${EXPERT_PROFILE:-/work/run/qwen4-all-experts.bin}"
EXPERT_RAM_MODE="${EXPERT_RAM_MODE:-resident}"
case "$EXPERT_RAM_MODE" in
  resident|mmap|arena) ;;
  *)
    echo "Unknown EXPERT_RAM_MODE: '$EXPERT_RAM_MODE' (valid: resident, mmap, arena)" >&2
    exit 1 ;;
esac
NR_HUGEPAGES="${NR_HUGEPAGES:-auto}"

# Speculative drafting: auto prefers QuantMind Uncensored-Agent DFlash2 for abliterated models (sc117/huihui) and OceanZ WiSE-FT for official, falling back to OceanZ -> RadixArk -> embedded blk.40 MTP (695 MiB)
DRAFTING="${DRAFTING:-auto}"
DF2_MODEL="${DF2_MODEL:-auto}"
DF2_SEL_Q4="${DF2_SEL_Q4:-1}"
if [[ -z "${DF2_PACK_CTR:-}" ]]; then
  _df2_suffix=".q4_0-selq4.pack"
  if [[ "$DF2_SEL_Q4" == "0" ]]; then
    _df2_suffix=".q4_0.pack"
  fi
  _pick_df2_pack() {
    local base="$1"
    if [[ "$DF2_SEL_Q4" == "0" && "$ACTION" == "start" ]] && docker exec "$CTR_NAME" test -f "${base}.q4_0.pack" 2>/dev/null; then
      echo "${base}.q4_0.pack"
    else
      echo "${base}.q4_0-selq4.pack"
    fi
  }
  case "$DF2_MODEL" in
    auto)
      if [[ "$ACTION" == "start" ]] && [[ "$MODEL" == "sc117" || "$MODEL" == "huihui" ]] && docker exec "$CTR_NAME" test -f "/work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-quantmind_unc_agent${_df2_suffix}" 2>/dev/null; then
        DF2_PACK_CTR="/work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-quantmind_unc_agent${_df2_suffix}"
      elif [[ "$ACTION" == "start" ]] && [[ "$MODEL" == "sc117" || "$MODEL" == "huihui" ]] && docker exec "$CTR_NAME" test -f /work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-quantmind_unc_agent.q4_0-selq4.pack 2>/dev/null; then
        DF2_PACK_CTR="/work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-quantmind_unc_agent.q4_0-selq4.pack"
      elif [[ "$ACTION" == "start" ]] && docker exec "$CTR_NAME" test -f "/work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-oceanz${_df2_suffix}" 2>/dev/null; then
        DF2_PACK_CTR="/work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-oceanz${_df2_suffix}"
      elif [[ "$ACTION" == "start" ]] && docker exec "$CTR_NAME" test -f /work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-oceanz.q4_0-selq4.pack 2>/dev/null; then
        DF2_PACK_CTR="/work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-oceanz.q4_0-selq4.pack"
      else
        DF2_PACK_CTR="$(_pick_df2_pack /work/Strata-data/dflash2/qwen4-35b-a3b-dflash2)"
      fi
      ;;
    quantmind|quantmind_unc|quantmind_unc_agent) DF2_PACK_CTR="$(_pick_df2_pack /work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-quantmind_unc_agent)" ;;
    blackwellboy|blackwellboy_be)              DF2_PACK_CTR="$(_pick_df2_pack /work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-blackwellboy_be)" ;;
    oceanz)    DF2_PACK_CTR="$(_pick_df2_pack /work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-oceanz)" ;;
    radixark)  DF2_PACK_CTR="$(_pick_df2_pack /work/Strata-data/dflash2/qwen4-35b-a3b-dflash2)" ;;
    dari|dari_agent) DF2_PACK_CTR="$(_pick_df2_pack /work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-dari_agent)" ;;
    incoai)    DF2_PACK_CTR="$(_pick_df2_pack /work/Strata-data/dflash2/qwen4-35b-a3b-dflash2-incoai)" ;;
    *)
      echo "Unknown DF2_MODEL: '$DF2_MODEL' (valid: auto, quantmind, blackwellboy, oceanz, radixark, dari, incoai)" >&2
      exit 1 ;;
  esac
fi
DF2_VOCAB_CTR="${DF2_VOCAB_CTR:-/work/Strata-data/dflash2/qwen4_vocab_144k.bin}"
DRAFT_CONF="${DRAFT_CONF:-0.30}"
DF2_MIN_T="${DF2_MIN_T:-2}"
DF2_LOOKUP_SKIP="${DF2_LOOKUP_SKIP:-8}"
DF2_SHADOW_SKIP="${DF2_SHADOW_SKIP:-8}"
DF2_ATTN_MODE="${DF2_ATTN_MODE:-causal}"
DF2_PROB="${DF2_PROB:-1}"
DF2_PROB_DT="${DF2_PROB_DT:-0.75}"
DF2_BLOCK_VERIFY="${DF2_BLOCK_VERIFY:-1}"
DF2_HEAD="${DF2_HEAD:-native}"
SPEC_MIN_P="${SPEC_MIN_P:-}"
SPEC_PROB="${SPEC_PROB:-}"
MTP_Q4="${MTP_Q4:-}"
DRAFT_RULE="${DRAFT_RULE:-learn}"
DRAFT_MTP_SPEC="${DRAFT_MTP_SPEC:-4}"
DRAFT_LOG="${DRAFT_LOG:-0}"
BATCH_MTP="${BATCH_MTP:-0}"
DF2_BYPASS="${DF2_BYPASS:-1}"
DF2_BYPASS_MIN_TPR="${DF2_BYPASS_MIN_TPR:-}"
DF2_BYPASS_CONSEC="${DF2_BYPASS_CONSEC:-}"
DF2_BYPASS_PROBE="${DF2_BYPASS_PROBE:-}"
DF2_BYPASS_LOG="${DF2_BYPASS_LOG:-0}"
DF2_LOG_MIB="${DF2_LOG_MIB:-512}"

DF2_DEFAULT_SPEC="${DF2_DEFAULT_SPEC:-8}"
MTP_DEFAULT_SPEC="${MTP_DEFAULT_SPEC:-4}"
ACTIVE_DRAFTER="off"
ACTIVE_DF2_HEAD="native"
ACTIVE_DF2_VOCAB=""
case "$DRAFTING" in
  auto)
    if [[ "$USE_MTP" == "1" ]]; then
      if [[ "$ACTION" == "start" ]] && docker exec "$CTR_NAME" test -f "$DF2_PACK_CTR" 2>/dev/null; then
        ACTIVE_DRAFTER="dflash2"
      elif [[ "$PARALLEL" -le 1 ]]; then
        ACTIVE_DRAFTER="mtp"
      else
        ACTIVE_DRAFTER="off"
      fi
    fi
    ;;
  dflash2|mtp|off)
    ACTIVE_DRAFTER="$DRAFTING"
    ;;
  dual|learn|both)
    ACTIVE_DRAFTER="dual"
    ;;
  *)
    echo "Unknown DRAFTING: $DRAFTING (valid: auto, dflash2, mtp, dual, off)" >&2
    exit 1 ;;
esac
case "$DRAFT_RULE" in
  learn|df2|mtp) ;;
  *)
    echo "Unknown DRAFT_RULE: $DRAFT_RULE (valid: learn, df2, mtp)" >&2
    exit 1 ;;
esac
if [[ "$ACTIVE_DRAFTER" == "dual" && "$PARALLEL" -gt 1 && "$ACTION" == "start" ]]; then
  echo "Error: DRAFTING=dual (--draft auto, runtime DFlash2<->MTP switching) only supports single-slot PARALLEL=1 (current preset=$PRESET has PARALLEL=$PARALLEL). Use --preset q5-512k / q5-mtp or set PARALLEL=1." >&2
  exit 1
fi
if [[ "$ACTIVE_DRAFTER" == "dflash2" || "$ACTIVE_DRAFTER" == "dual" ]]; then
  if [[ "$SPEC_SET" == "0" ]]; then
    SPEC="$DF2_DEFAULT_SPEC"
  fi
  case "$DF2_HEAD" in
    auto)
      if [[ "$ACTION" == "start" ]] && [[ -n "$DF2_VOCAB_CTR" ]] && docker exec "$CTR_NAME" test -f "$DF2_VOCAB_CTR" 2>/dev/null; then
        ACTIVE_DF2_HEAD="pruned"
        ACTIVE_DF2_VOCAB="$DF2_VOCAB_CTR"
      else
        ACTIVE_DF2_HEAD="native"
      fi
      ;;
    pruned)
      ACTIVE_DF2_HEAD="pruned"
      ACTIVE_DF2_VOCAB="$DF2_VOCAB_CTR"
      ;;
    native)
      ACTIVE_DF2_HEAD="native"
      ;;
    *)
      echo "Unknown DF2_HEAD: $DF2_HEAD (valid: auto, pruned, native)" >&2
      exit 1 ;;
  esac
fi
if [[ "$ACTIVE_DRAFTER" == "mtp" ]]; then
  if [[ "$SPEC_SET" == "0" ]]; then
    SPEC="$MTP_DEFAULT_SPEC"
  fi
  if [[ "$SPEC_COST_SET" == "0" ]]; then
    SPEC_COST=1
  fi
  if [[ "$SPEC_PROB_SET" == "0" ]]; then
    SPEC_PROB=1
  fi
  if [[ "$PARALLEL" -gt 1 && "$ACTION" == "start" ]]; then
    echo "Note: DRAFTING=mtp on PARALLEL=$PARALLEL uses MTP-1207 (spec=$SPEC) for solo requests; multi-slot --batch-mtp stays off unless BATCH_MTP=1 (for single-slot MTP-1207 prefer --preset q5-512k)." >&2
  fi
fi
if [[ "$ACTIVE_DRAFTER" == "dual" ]]; then
  if [[ "$SPEC_COST_SET" == "0" ]]; then
    SPEC_COST=1
  fi
  if [[ "$SPEC_PROB_SET" == "0" ]]; then
    SPEC_PROB=1
  fi
fi
if [[ "$ACTIVE_DRAFTER" == "off" ]]; then
  USE_MTP=0
  if [[ "$SPEC_SET" == "0" && "$SPEC" -gt 4 ]]; then
    SPEC=4
  fi
fi

# Parallel & KV streaming handoff optimizations (gfx906 does not auto-enable arch_defaults parallel_stack_table)
CKPT_POOL="${CKPT_POOL:-1}"
CKPT_POOL_READY="${CKPT_POOL_READY:-4}"
PARK_HOST_MEMCPY="${PARK_HOST_MEMCPY:-1}"
SLOT_CKPT_MOVE="${SLOT_CKPT_MOVE:-1}"
SLOT_COPY_DIRECT="${SLOT_COPY_DIRECT:-1}"
SLOT_COPY_BATCHSYNC="${SLOT_COPY_BATCHSYNC:-1}"
SLOT_CKPT_KV_DIRECT="${SLOT_CKPT_KV_DIRECT:-1}"
KV_COPY_RESIDENT="${KV_COPY_RESIDENT:-1}"
BATCH_GDN_GROUPS="${BATCH_GDN_GROUPS:-1}"
BATCH_ATTN_ROWS="${BATCH_ATTN_ROWS:-1}"
QSA_SLOTS="${QSA_SLOTS:-1}"
BATCH_QSA_STREAM_OPT="${BATCH_QSA_STREAM_OPT:-1}"
BATCH_DF2_FIXED="${BATCH_DF2_FIXED:-}"
BATCH_DF2_CONF="${BATCH_DF2_CONF:-}"
BATCH_DF2_MAXX="${BATCH_DF2_MAXX:-}"
BATCH_DF2_WIN_CAP="${BATCH_DF2_WIN_CAP:-}"

# RAM + NVMe SSD two-tier conversation cache (unified cross-model 200 GiB LRU shared pool; per-model buckets prevent KV/fp collisions)
CONV_CACHE_MIB="${CONV_CACHE_MIB:-49152}"
CONV_CACHE_SLOTS="${CONV_CACHE_SLOTS:-64}"
CONV_SPILL_MIB="${CONV_SPILL_MIB:-204800}"
CONV_SPILL_POOL_ROOT="${CONV_SPILL_POOL_ROOT:-/work/Strata-data/conversation-spill-pool}"
CONV_SPILL_SHARED_POOL="${CONV_SPILL_SHARED_POOL:-1}"
CONV_SPILL_DIR_SET=0; [[ -n "${CONV_SPILL_DIR:-}" ]] && CONV_SPILL_DIR_SET=1
CONV_SPILL_SUBDIR="qwen4-${MODEL}-${QUANT}"
CONV_SPILL_DIR="${CONV_SPILL_DIR:-${CONV_SPILL_POOL_ROOT}/${CONV_SPILL_SUBDIR}}"
CONV_SPILL_PERSIST="${CONV_SPILL_PERSIST:-1}"
CONV_CACHE_MIN_FREE_MIB="${CONV_CACHE_MIN_FREE_MIB:-}"
CONV_CACHE_MIN_TOKENS="${CONV_CACHE_MIN_TOKENS:-}"
EXACT_REPLY_CACHE="${EXACT_REPLY_CACHE:-1}"
BYTE_PREFIX_ALIGN="${BYTE_PREFIX_ALIGN:-1}"
DECODE_CKPT_INTERVAL="${DECODE_CKPT_INTERVAL:-16384}"
DECODE_CKPT_KEEP="${DECODE_CKPT_KEEP:-3}"
RESTORE_REASONING="${RESTORE_REASONING:-${STRATA_RESTORE_REASONING:-1}}"
SHORT_READ="${SHORT_READ:-128}"
REASONING_CLOSE_RETRY="${REASONING_CLOSE_RETRY:-1}"
DEFAULT_TEMP="${DEFAULT_TEMP:-}"

# CPU Vision encoder (own-tower strata-vision, 0 VRAM, ~916 MiB host RAM)
VISION="${VISION:-cpu}"
VISION_EXE_CTR="${VISION_EXE_CTR:-/work/Strata/build-vision/bin/strata-vision}"
VISION_MMPROJ_HOST="${VISION_MMPROJ_HOST:-$WORK_ROOT/models/mmproj-Qwen4-35B-A3B-BF16.gguf}"
VISION_MMPROJ_CTR="${VISION_MMPROJ_CTR:-/models/mmproj-Qwen4-35B-A3B-BF16.gguf}"
VISION_THREADS="${VISION_THREADS:-18}"
VISION_MAX_TOKENS="${VISION_MAX_TOKENS:-1024}"
ACTIVE_VISION="off"
if [[ "$VISION" == "cpu" ]] && [[ -f "$VISION_MMPROJ_HOST" ]] && [[ "$ACTION" == "start" ]] && docker exec "$CTR_NAME" test -x "$VISION_EXE_CTR" 2>/dev/null; then
  ACTIVE_VISION="cpu"
fi

PLE_MODE="${PLE_MODE:-auto}"
PLE_Q8="${PLE_Q8:-auto}"
PLE_Q8_HOST="${PLE_Q8_HOST:-$WORK_ROOT/models/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-PLE-Q8_0.gguf}"
PLE_Q8_CTR="${PLE_Q8_CTR:-/models/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-PLE-Q8_0.gguf}"
PLE_BF16_HOST="${PLE_BF16_HOST:-$WORK_ROOT/models/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-BF16.gguf}"
PLE_BF16_CTR="${PLE_BF16_CTR:-/models/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-BF16.gguf}"
G2_SET=0; [[ -n "${G2_CTR:-}" ]] && G2_SET=1
ACTIVE_PLE="default"

if [[ "$QUANT" == "q6_k_xl" ]]; then
  if [[ "$MODEL" == "sc117" ]]; then
    PACK_CTR="${PACK_CTR:-/work/Strata-data/packs/sc117_qwen4_q6kxl}"
    G1_CTR="${G1_CTR:-/models/SC117-Qwen4-35B-A3B-abliterated-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf}"
    # Reuse existing on-disk PLE-Q8_0 / BF16 Engram (NEVER require/re-download 20.27 GiB Q6_K shard 2 ngram)
    G2_CTR="${G2_CTR:-$PLE_Q8_CTR}"
    MTP_CTR="${MTP_CTR:-/work/Strata-data/mtp/qwen4_q5kxl_rt}"
  else
    PACK_CTR="${PACK_CTR:-/work/Strata-data/packs/qwen4_q6kxl}"
    G1_CTR="${G1_CTR:-/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf}"
    G2_CTR="${G2_CTR:-$PLE_Q8_CTR}"
    MTP_CTR="${MTP_CTR:-/work/Strata-data/mtp/qwen4_q5kxl_rt}"
  fi
  MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b-q6}"
  ACTIVE_PLE="q8_0"
elif [[ "$QUANT" == "q5_k_xl" ]]; then
  if [[ "$MODEL" == "sc117" ]]; then
    PACK_CTR="${PACK_CTR:-/work/Strata-data/packs/sc117_qwen4_q5kxl}"
    G1_CTR="${G1_CTR:-/models/SC117-Qwen4-35B-A3B-abliterated-GGUF/UD-Q5_K_XL/Qwen4-35B-A3B-abliterated-UD-Q5_K_XL-00001-of-00002.gguf}"
    G2_CTR="${G2_CTR:-/models/SC117-Qwen4-35B-A3B-abliterated-GGUF/UD-Q5_K_XL/Qwen4-35B-A3B-abliterated-UD-Q5_K_XL-00002-of-00002.gguf}"
    # blk.40 (30/30 MTP tensors synced to e45bb952) and shard 2 / Q8_0 Engram are bit-identical to official UD-Q5_K_XL
    MTP_CTR="${MTP_CTR:-/work/Strata-data/mtp/qwen4_q5kxl_rt}"
  elif [[ "$MODEL" == "huihui" ]]; then
    PACK_CTR="${PACK_CTR:-/work/Strata-data/packs/huihui_qwen4_q5kxl}"
    G1_CTR="${G1_CTR:-/models/Huihui-Qwen4-35B-A3B-abliterated-GGUF/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf}"
    G2_CTR="${G2_CTR:-/models/Huihui-Qwen4-35B-A3B-abliterated-GGUF/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf}"
    # blk.40 (30/30 MTP tensors) and shard 2 / Q8_0 Engram are bit-identical to official UD-Q5_K_XL
    MTP_CTR="${MTP_CTR:-/work/Strata-data/mtp/qwen4_q5kxl_rt}"
  else
    PACK_CTR="${PACK_CTR:-/work/Strata-data/packs/qwen4_q5kxl}"
    G1_CTR="${G1_CTR:-/models/Qwen4-35B-A3B-GGUF/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf}"
    G2_CTR="${G2_CTR:-/models/Qwen4-35B-A3B-GGUF/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf}"
    MTP_CTR="${MTP_CTR:-/work/Strata-data/mtp/qwen4_q5kxl_rt}"
  fi
  MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b-q5}"
  ACTIVE_PLE="q5_1"
else
  PACK_CTR="${PACK_CTR:-/work/Strata-data/packs/qwen4_q4kxl}"
  G1_CTR="${G1_CTR:-/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
  G2_CTR="${G2_CTR:-/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf}"
  MTP_CTR="${MTP_CTR:-/work/Strata-data/mtp/qwen4_rt}"
  MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b-q4}"
  ACTIVE_PLE="iq4_nl"
fi
if [[ "$G2_SET" == "0" ]]; then
  case "$PLE_MODE" in
    bf16|BF16)
      G2_CTR="$PLE_BF16_CTR"
      ACTIVE_PLE="bf16"
      if [[ "$CONV_SPILL_DIR_SET" == "0" ]]; then
        CONV_SPILL_SUBDIR="qwen4-${MODEL}-${QUANT}-engram-bf16"
        CONV_SPILL_DIR="${CONV_SPILL_POOL_ROOT}/${CONV_SPILL_SUBDIR}"
      fi
      if [[ "$CONV_CACHE_MIB_SET" == "0" ]] && [[ "$CONV_CACHE_MIB" -gt 24576 ]]; then
        CONV_CACHE_MIB=24576
      fi
      ;;
    q8|Q8|q8_0|Q8_0)
      G2_CTR="$PLE_Q8_CTR"
      ACTIVE_PLE="q8_0"
      ;;
    shard2|default)
      ;;
    auto)
      if [[ "$PLE_Q8" == "1" ]] || { [[ "$PLE_Q8" == "auto" ]] && [[ -f "$PLE_Q8_HOST" ]]; }; then
        G2_CTR="$PLE_Q8_CTR"
        ACTIVE_PLE="q8_0"
      fi
      ;;
    *)
      echo "Unknown PLE_MODE: '$PLE_MODE' (valid: auto, q8, bf16, shard2)" >&2
      exit 1 ;;
  esac
else
  case "$G2_CTR" in
    *BF16*|*bf16*) ACTIVE_PLE="bf16" ;;
    *Q8_0*|*q8_0*) ACTIVE_PLE="q8_0" ;;
    *) ACTIVE_PLE="custom" ;;
  esac
fi
if [[ "$CONV_SPILL_DIR_SET" == "0" && "$KV_TYPE" != "fp16" ]]; then
  CONV_SPILL_SUBDIR="${CONV_SPILL_SUBDIR}-kv-${KV_TYPE}"
  CONV_SPILL_DIR="${CONV_SPILL_POOL_ROOT}/${CONV_SPILL_SUBDIR}"
fi

RUN_HOST="$WORK_ROOT/run"
CFG_HOST="$RUN_HOST/qwen4-35b-prod.cfg.json"
CFG_CTR="/work/run/qwen4-35b-prod.cfg.json"
ENG_LOG_HOST="$RUN_HOST/qwen4-35b-prod-engine.log"
ENG_LOG_CTR="/work/run/qwen4-35b-prod-engine.log"
SRV_LOG_HOST="$RUN_HOST/qwen4-35b-prod-server.log"
PID_HOST="$RUN_HOST/qwen4-35b-prod-${PORT}.pid"

case "$HOST" in
  0.0.0.0|"::"|"[::]") PROBE_HOST="127.0.0.1" ;;
  *) PROBE_HOST="$HOST" ;;
esac

SRV_PAT="serve\.server.*qwen4-35b-prod.*--port[[:space:]]+${PORT}([[:space:]]|\$)"
ENG_PAT="${BUILD_DIR}/strata[[:space:]]+--serve"
VIS_SELF_PAT="build-vision/bin/[s]trata-vision.*Qwen4"
ALL_SRV_PAT="[s]erve\.server"
ALL_ENG_PAT="build-(714|q4lite-mi50)/strata[[:space:]]+--serve"
ALL_VIS_PAT="build-vision/bin/[s]trata-vision"

stop_srv() {
  local mode="${1:-self}"
  local srv_p="$SRV_PAT" eng_p="$ENG_PAT" vis_p="$VIS_SELF_PAT"
  if [[ "$mode" == "all" ]]; then
    srv_p="$ALL_SRV_PAT"
    eng_p="$ALL_ENG_PAT"
    vis_p="$ALL_VIS_PAT"
  fi
  if [[ -f "$PID_HOST" ]]; then
    local host_pid
    host_pid="$(cat "$PID_HOST" 2>/dev/null || true)"
    if [[ -n "$host_pid" ]] && kill -0 "$host_pid" 2>/dev/null; then
      kill -TERM "$host_pid" 2>/dev/null || true
    fi
  fi
  docker exec "$CTR_NAME" pkill -TERM -f "$srv_p" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! docker exec "$CTR_NAME" pgrep -f "($srv_p|$eng_p|$vis_p)" >/dev/null 2>&1; then
      rm -f "$PID_HOST"
      return 0
    fi
    sleep 0.5
  done
  docker exec "$CTR_NAME" pkill -TERM -f "$eng_p" 2>/dev/null || true
  docker exec "$CTR_NAME" pkill -TERM -f "$vis_p" 2>/dev/null || true
  for _ in $(seq 1 10); do
    if ! docker exec "$CTR_NAME" pgrep -f "($srv_p|$eng_p|$vis_p)" >/dev/null 2>&1; then
      rm -f "$PID_HOST"
      return 0
    fi
    sleep 0.5
  done
  docker exec "$CTR_NAME" pkill -KILL -f "$srv_p" 2>/dev/null || true
  docker exec "$CTR_NAME" pkill -KILL -f "$eng_p" 2>/dev/null || true
  docker exec "$CTR_NAME" pkill -KILL -f "$vis_p" 2>/dev/null || true
  rm -f "$PID_HOST"
  sleep 1
}

apply_hugepages() {
  local want="$NR_HUGEPAGES"
  if [[ "$want" == "keep" || -z "$want" ]]; then
    return 0
  fi
  if [[ "$want" == "auto" ]]; then
    # Qwen4-35B-A3B fits 100% of experts (10,240/10,240) in MI50 32GB VRAM; the CPU expert pool never runs,
    # so static 2 MiB hugepages (needed for Qwen3.8-Next's CPU expert pool) are unnecessary here.
    want=0
  fi
  if ! [[ "$want" =~ ^[0-9]+$ ]]; then
    echo "Warning: ignoring invalid NR_HUGEPAGES='$want' (expected auto, keep, or non-negative integer)" >&2
    return 0
  fi
  local cur
  cur="$(awk '/^HugePages_Total:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)"
  if [[ "$cur" == "$want" ]]; then
    return 0
  fi
  local helper="/usr/local/sbin/strata-set-hugepages"
  if [[ $EUID -eq 0 ]]; then
    if [[ -x "$helper" ]]; then
      "$helper" "$want" || true
    else
      sysctl -w "vm.nr_hugepages=$want" >/dev/null 2>&1 || true
    fi
  elif [[ -x "$helper" ]]; then
    if ! sudo -n "$helper" "$want"; then
      echo "Note: skipped vm.nr_hugepages=$want (current=$cur; install $helper with NOPASSWD sudo to auto-adjust)" >&2
    fi
  elif sudo -n sysctl -w "vm.nr_hugepages=$want" >/dev/null 2>&1; then
    :
  else
    echo "Note: skipped vm.nr_hugepages=$want (current=$cur; install $helper with NOPASSWD sudo to auto-adjust)" >&2
  fi
}

case "$ACTION" in
  stop)
    stop_srv
    echo "Stopped Qwen4-35B-A3B server."
    exit 0 ;;
  status)
    docker exec "$CTR_NAME" pgrep -af "($SRV_PAT|$ENG_PAT)" || echo "Not running."
    curl -fsS "http://${PROBE_HOST}:${PORT}/health" 2>/dev/null && echo "" || true
    exit 0 ;;
  logs)
    if [[ "$LOG_KIND" == "engine" ]]; then
      tail -n 80 -f "$ENG_LOG_HOST"
    else
      tail -n 80 -f "$SRV_LOG_HOST"
    fi
    exit 0 ;;
  build)
    docker exec "$CTR_NAME" bash -lc "
      set -e
      export ROCM_PATH=/opt/rocm
      cmake -S $REPO_CTR/engine -B $BUILD_DIR -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
        -DSTRATA_BUILD_INKLING=OFF \
        -DSTRATA_GEOMETRY=q4_lite \
        -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
        -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
      cmake --build $BUILD_DIR --target strata -j16
    "
    echo "Built $BUILD_DIR/strata (q4_lite, gfx906)."
    exit 0 ;;
esac

# Pre-flight verify model/pack/PLE exist before overwriting config or stopping any running service
for _req in "$G1_CTR" "$G2_CTR" "$PACK_CTR/native_experts.txt"; do
  if ! docker exec "$CTR_NAME" test -r "$_req" 2>/dev/null; then
    echo "Error: required model artifact missing/unreadable in $CTR_NAME: $_req (model=$MODEL quant=$QUANT)" >&2
    exit 1
  fi
done

# Stage Q4-21 Pillar 1B: INT8 KV presets default PA_FAST=1 (4 blk/CU i8_v2: 200K qsa attn 17.36s -> 10.42s, 9/9 NIAH, +0.0001 KL delta).
# FP16 presets keep PA_FAST=0 (100% HBM2-bound, 0 ms speedup from PA_FAST=1). Overridable via PA_FAST=0|1.
if [[ -z "${PA_FAST:-}" ]]; then
  if [[ "$KV_TYPE" == "int8" ]]; then PA_FAST=1; else PA_FAST=0; fi
fi

# Stage Q4-21 Pillar 2: Opt-in FWHT-64 + Q4_0_SOA64 sdot8 W4A4 prefill (default OFF = 0, +0 B VRAM, 100% lossless prefill; decode is always 100% lossless).
# Modes: 0|off (default), 1|on|blk32 (MoE+Dense BLK=32, 9/9 NIAH, PPL 1.031), moe (MoE-only W4A4, Dense lossless W8A8), max|blk256 (MoE+Dense BLK=256, 9/9 NIAH, 3,200+ tok/s).
TURBO_PREFILL="${TURBO_PREFILL:-0}"
case "$TURBO_PREFILL" in
  0|off|OFF|false|none|"")
    TURBO_PREFILL="0"
    ;;
  1|on|ON|true|blk32)
    TURBO_PREFILL="1"
    : "${STRATA_GFX906_MOE_PF_W4A4:=2}"
    : "${STRATA_GFX906_DENSE_PF_W4A4:=1}"
    : "${STRATA_GFX906_DENSE_W4A4_BLK:=32}"
    ;;
  moe|MOE)
    TURBO_PREFILL="moe"
    : "${STRATA_GFX906_MOE_PF_W4A4:=2}"
    : "${STRATA_GFX906_DENSE_PF_W4A4:=0}"
    ;;
  max|MAX|blk256)
    TURBO_PREFILL="max"
    : "${STRATA_GFX906_MOE_PF_W4A4:=2}"
    : "${STRATA_GFX906_DENSE_PF_W4A4:=1}"
    : "${STRATA_GFX906_DENSE_W4A4_BLK:=256}"
    ;;
  *)
    echo "Unknown TURBO_PREFILL: '$TURBO_PREFILL' (valid: 0|off, 1|blk32, moe, max|blk256)" >&2
    exit 1 ;;
esac

mkdir -p "$RUN_HOST"

# Generate server JSON config cleanly
python3 - << PY
import json
args = [
    "--pack", "$PACK_CTR",
    "--native", "$G1_CTR",
    "--ple-gguf", "$G2_CTR",
    "--expert-profile", "$EXPERT_PROFILE",
    "--ple-io", "ram",
    "--expert-cache", "auto",
    "--prefill", "auto",
    "--spec", "$SPEC",
    "--max-context", "$CTX",
    "--kv", "$KV_TYPE",
    "--vram-reserve-mib", "$VRAM_RESERVE_MIB",
    "--pool-workers", "$POOL_WORKERS",
    "--aux-cpus", "$AUX_CPUS",
    "--pcie-frac", "0",
    "--short-read", "$SHORT_READ",
]
if "$EXPERT_RAM_MODE" == "resident":
    args += ["--resident-experts"]
elif "$EXPERT_RAM_MODE" == "mmap":
    args += ["--mmap-experts"]
if int("$KV_RESIDENT") > 0:
    args += ["--kv-resident", "$KV_RESIDENT"]
if "$CONV_CACHE_MIB":
    args += ["--conversation-cache-mib", "$CONV_CACHE_MIB"]
if "$CONV_CACHE_SLOTS":
    args += ["--conversation-cache-slots", "$CONV_CACHE_SLOTS"]
if "$CONV_SPILL_MIB":
    args += ["--conversation-spill-mib", "$CONV_SPILL_MIB"]
if "$CONV_SPILL_DIR":
    args += ["--conversation-spill-dir", "$CONV_SPILL_DIR"]
if "$CONV_SPILL_PERSIST" == "1":
    args += ["--conversation-spill-persist"]
if "$CONV_CACHE_MIN_FREE_MIB":
    args += ["--conversation-cache-min-free-mib", "$CONV_CACHE_MIN_FREE_MIB"]
if "$CONV_CACHE_MIN_TOKENS":
    args += ["--conversation-cache-min-tokens", "$CONV_CACHE_MIN_TOKENS"]
if "$ACTIVE_DRAFTER" == "dflash2":
    args += [
        "--draft", "dflash2",
        "--draft-model", "$DF2_PACK_CTR",
        "--draft-tap", "block-input",
        "--draft-fallback", "none",
        "--draft-conf", "$DRAFT_CONF",
    ]
    if "$ACTIVE_DF2_VOCAB":
        args += ["--mtp-draft-vocab", "$ACTIVE_DF2_VOCAB"]
elif "$ACTIVE_DRAFTER" == "dual":
    args += [
        "--mtp", "$MTP_CTR", "--mtp-hnorm", "stream",
        "--draft", "auto",
        "--draft-rule", "$DRAFT_RULE",
        "--draft-mtp-spec", "$DRAFT_MTP_SPEC",
        "--draft-model", "$DF2_PACK_CTR",
        "--draft-tap", "block-input",
        "--draft-conf", "$DRAFT_CONF",
    ]
    if "$ACTIVE_DF2_VOCAB":
        args += ["--mtp-draft-vocab", "$ACTIVE_DF2_VOCAB"]
    if "$SPEC_MIN_P":
        args += ["--spec-min-p", "$SPEC_MIN_P"]
    if "$MTP_Q4":
        args += ["--mtp-q4", "$MTP_Q4"]
elif "$ACTIVE_DRAFTER" == "mtp":
    args += ["--mtp", "$MTP_CTR", "--mtp-hnorm", "stream"]
    if "$SPEC_MIN_P":
        args += ["--spec-min-p", "$SPEC_MIN_P"]
    if "$MTP_Q4":
        args += ["--mtp-q4", "$MTP_Q4"]
    if int("$PARALLEL") >= 2 and "$BATCH_MTP" == "1":
        args += ["--batch-mtp"]

env = {
    "STRATA_HEAD_SOA": "1",
    "STRATA_GDN_RG8": "1",
    "STRATA_HC_UPMIX": "1",
    "STRATA_HC_DOWN_FUSE": "1",
    "STRATA_GDN_STATE_FP16": "0",
    "STRATA_NAN_GUARD": "1",
    "STRATA_ARENA_RAM_WAIT_S": "0",
    "STRATA_SH_STREAM": "0",
    "STRATA_HIP_PROMPT_F16": "1",
    "STRATA_GFX906_PROMPT_ATTN": "1",
    "STRATA_GFX906_ATTN_QUERY_SWIZZLE": "1",
    "STRATA_GFX906_ATTN_REDUCE12": "1",
    "STRATA_GFX906_ATTN_F16": "1",
    "STRATA_GFX906_ATTN_DOT2": "2",
    "STRATA_GDN_HEAD": "1",
    "STRATA_GDN_PP": "2",
    "STRATA_SELECT_SIMT": "2",
    "STRATA_HIP_SWIGLU_FUSED": "1",
    "STRATA_HC_Q8": "1",
    "STRATA_HC_Q8_GFX906": "$HC_Q8_MODE",
    "STRATA_GR_GFX906_BF16": "3",
    "STRATA_QFUSE": "1",
    "STRATA_NORM_ROPE": "1",
    "STRATA_DF_PLE": "1",
    "STRATA_MMVQ_FAST": "1",
    "STRATA_PA_FAST": "$PA_FAST",
    "STRATA_GFX906_PA_I8_V2": "${STRATA_GFX906_PA_I8_V2:-1}",
    "STRATA_GDN_CHUNKED": "1",
    "STRATA_GR_SPLIT": "1",
    "STRATA_GR_DOWN_ROWS": "1",
    "STRATA_LFUSE": "1",
    "STRATA_VERIFY_QDEDUP": "1",
    "STRATA_HEAD_MIX_MULTI": "1",
    "STRATA_TSUM": "1",
    "STRATA_SMALL_UNR": "3",
    "STRATA_SCORES_THREAD": "1",
    "STRATA_TOPK_SAMPLE": "1",
    "STRATA_TOPK_SPLIT": "1",
    "STRATA_GDN_CONVL2": "1",
    "STRATA_GDN_NOY": "1",
    "STRATA_CVEC_FUSE": "1",
    "STRATA_PLE_BATCH": "1",
    "STRATA_PLE_COMPACT": "${PLE_COMPACT:-1}",
    "STRATA_PLE_COPY_STREAM": "${PLE_COPY_STREAM:-1}",
    "STRATA_ATTN_MERGE_V2": "1",
    "STRATA_FUSE_HITS": "1",
    "STRATA_FUSE_WAIT": "1",
    "STRATA_FUSE_HEAD_GR": "1",
    "STRATA_DENSE_I8": "1",
    "STRATA_DENSE_I8_BLK": "128",
    "STRATA_DENSE_I8_ROT": "1",
    "STRATA_DENSE_I8_QV2": "1",
    "STRATA_DENSE_I8_ROT64": "0",
    "STRATA_DENSE_I8_ROT_BLOCK": "256",
    "STRATA_DENSE_I8_F32O": "1",
    "STRATA_DENSE_I8_UPMIX": "0",
    "STRATA_DENSE_I8_MIN_N": "512",
    "STRATA_DENSE_I8_SLICE_MIB": "64",
    "STRATA_MTP_FULL_HEAD": "1",
    "STRATA_DF2_HEAD": "$ACTIVE_DF2_HEAD",
    "STRATA_DF2_PROB": "$DF2_PROB",
    "STRATA_DF2_PROB_DT": "$DF2_PROB_DT",
    "STRATA_DF2_BLOCK_VERIFY": "$DF2_BLOCK_VERIFY",
    "STRATA_DF2_MIN_T": "$DF2_MIN_T",
    "STRATA_DF2_LOOKUP_SKIP": "$DF2_LOOKUP_SKIP",
    "STRATA_DF2_SHADOW_SKIP": "$DF2_SHADOW_SKIP",
    "STRATA_DF2_ATTN_MODE": "$DF2_ATTN_MODE",
    "STRATA_DF2_BYPASS": "$DF2_BYPASS",
    "STRATA_DF2_BYPASS_LOG": "$DF2_BYPASS_LOG",
    "STRATA_DF2_LOG_MIB": "$DF2_LOG_MIB",
    "STRATA_CKPT_POOL": "$CKPT_POOL",
    "STRATA_CKPT_POOL_READY": "$CKPT_POOL_READY",
    "STRATA_PARK_HOST_MEMCPY": "$PARK_HOST_MEMCPY",
    "STRATA_KV_RESTORE_PREWARM": "${KV_RESTORE_PREWARM:-1}",
    "STRATA_DECODE_CKPT_INTERVAL": "$DECODE_CKPT_INTERVAL",
    "STRATA_DECODE_CKPT_KEEP": "$DECODE_CKPT_KEEP",
}
if "$EXPERT_RAM_MODE" in ("resident", "mmap"):
    # All 10,240 Qwen4-35B-A3B experts live in VRAM; disable file-tier IO prefetch threads so aux-cpus stay quiet
    env["STRATA_IO_PREFETCH"] = "0"
for _k, _v in [
    ("STRATA_DF2_BYPASS_MIN_TPR", "$DF2_BYPASS_MIN_TPR"),
    ("STRATA_DF2_BYPASS_CONSEC", "$DF2_BYPASS_CONSEC"),
    ("STRATA_DF2_BYPASS_PROBE", "$DF2_BYPASS_PROBE"),
]:
    if _v:
        env[_k] = _v
if int("$PARALLEL") >= 2:
    env.update({
        "STRATA_SLOT_CKPT_MOVE": "$SLOT_CKPT_MOVE",
        "STRATA_SLOT_COPY_DIRECT": "$SLOT_COPY_DIRECT",
        "STRATA_SLOT_COPY_BATCHSYNC": "$SLOT_COPY_BATCHSYNC",
        "STRATA_SLOT_CKPT_KV_DIRECT": "$SLOT_CKPT_KV_DIRECT",
        "STRATA_KV_COPY_RESIDENT": "$KV_COPY_RESIDENT",
        "STRATA_BATCH_GDN_GROUPS": "$BATCH_GDN_GROUPS",
        "STRATA_BATCH_ATTN_ROWS": "$BATCH_ATTN_ROWS",
        "STRATA_QSA_SLOTS": "$QSA_SLOTS",
        "STRATA_BATCH_QSA_STREAM_OPT": "$BATCH_QSA_STREAM_OPT",
        "STRATA_BATCH_DF2": "1" if "$ACTIVE_DRAFTER" == "dflash2" else "0",
        "STRATA_BATCH_SELF_COMMIT": "0" if "$ACTIVE_DRAFTER" == "dflash2" else "1",
    })
    for _k, _v in [
        ("STRATA_BATCH_DF2_FIXED", "$BATCH_DF2_FIXED"),
        ("STRATA_BATCH_DF2_CONF", "$BATCH_DF2_CONF"),
        ("STRATA_BATCH_DF2_MAXX", "$BATCH_DF2_MAXX"),
        ("STRATA_BATCH_DF2_WIN_CAP", "$BATCH_DF2_WIN_CAP"),
    ]:
        if _v:
            env[_k] = _v
if "$CONV_SPILL_SHARED_POOL" == "1" and "$CONV_SPILL_PERSIST" == "1" and "$CONV_SPILL_MIB" not in ("", "0"):
    env["STRATA_SPILL_POOL_ROOT"] = "$CONV_SPILL_POOL_ROOT"
if "$SPEC_COST" == "1":
    env["STRATA_SPEC_COST"] = "1"
if "$SPEC_PROB" == "1":
    env["STRATA_SPEC_PROB"] = "1"
if "$DRAFT_LOG" == "1":
    env["STRATA_DRAFT_LOG"] = "1"
for _k, _v in [
    ("STRATA_Q8_SOA64", "${STRATA_Q8_SOA64:-}"),
    ("STRATA_Q8_SOA64_OUT", "${STRATA_Q8_SOA64_OUT:-}"),
    ("STRATA_HC_Q8_SOA64", "${STRATA_HC_Q8_SOA64:-}"),
    ("STRATA_BF16_W64_V2", "${STRATA_BF16_W64_V2:-}"),
    ("STRATA_DF2_Q4_SOA64", "${STRATA_DF2_Q4_SOA64:-}"),
    ("STRATA_DF2_RING_FP16", "${STRATA_DF2_RING_FP16:-}"),
    ("STRATA_DF2_ATTN_CHUNK", "${STRATA_DF2_ATTN_CHUNK:-}"),
    ("STRATA_PF_LAST_KV_ONLY", "${STRATA_PF_LAST_KV_ONLY:-}"),
    ("STRATA_QSA_SCORES_GFX906", "${STRATA_QSA_SCORES_GFX906:-}"),
    ("STRATA_MOE_SH9", "${STRATA_MOE_SH9:-}"),
    ("STRATA_HEAD_SPLIT4", "${STRATA_HEAD_SPLIT4:-}"),
    ("STRATA_NATIVE_DENSE_ARENA", "${STRATA_NATIVE_DENSE_ARENA:-}"),
    ("STRATA_QSA_DEC_FUSED", "${STRATA_QSA_DEC_FUSED:-}"),
    ("STRATA_SOLO_DF2_DEFER", "${STRATA_SOLO_DF2_DEFER:-}"),
    ("STRATA_PF_SKIP_DEAD_MIXED", "${STRATA_PF_SKIP_DEAD_MIXED:-}"),
    ("STRATA_PF_DF2_TAP_BF16", "${STRATA_PF_DF2_TAP_BF16:-}"),
    ("STRATA_PLE_ASYNC_PREUPLOAD", "${STRATA_PLE_ASYNC_PREUPLOAD:-}"),
    ("STRATA_PF_FUSE_HC_SILU", "${STRATA_PF_FUSE_HC_SILU:-}"),
    ("STRATA_HIP_ELASTIC_KV_FIX", "${STRATA_HIP_ELASTIC_KV_FIX:-}"),
    ("STRATA_PREFILL_YIELD_TOKENS", "${STRATA_PREFILL_YIELD_TOKENS:-}"),
    ("STRATA_PREFILL_YIELD_MODE", "${STRATA_PREFILL_YIELD_MODE:-}"),
    ("STRATA_PREFILL_YIELD_CHUNK", "${STRATA_PREFILL_YIELD_CHUNK:-}"),
    ("STRATA_PREFILL_YIELD_MIN_WAIT_MS", "${STRATA_PREFILL_YIELD_MIN_WAIT_MS:-}"),
    ("STRATA_PREFILL_YIELD_STEPS", "${STRATA_PREFILL_YIELD_STEPS:-}"),
    ("STRATA_DF2_DINKELBACH", "${STRATA_DF2_DINKELBACH:-}"),
    ("STRATA_KV_EARLY_PF", "${STRATA_KV_EARLY_PF:-}"),
    ("STRATA_QSA_ATTN_I8_SDOT4", "${STRATA_QSA_ATTN_I8_SDOT4:-}"),
    ("STRATA_GFX906_QSA_SLOTS_I8", "${STRATA_GFX906_QSA_SLOTS_I8:-}"),
    ("STRATA_GFX906_PA_I8_SDOT4", "${STRATA_GFX906_PA_I8_SDOT4:-}"),
    ("STRATA_GFX906_DENSE_Q8_GEMM", "${STRATA_GFX906_DENSE_Q8_GEMM:-}"),
    ("STRATA_GFX906_DENSE_Q8_SGPR", "${STRATA_GFX906_DENSE_Q8_SGPR:-}"),
    ("STRATA_GFX906_PA_F16_V2", "${STRATA_GFX906_PA_F16_V2:-}"),
    ("STRATA_MOE_SOA64_SH9_T8", "${STRATA_MOE_SOA64_SH9_T8:-}"),
    ("STRATA_Q8_SOA64_HIER_KS4", "${STRATA_Q8_SOA64_HIER_KS4:-}"),
    ("STRATA_DF2_GU_SWIGLU", "${STRATA_DF2_GU_SWIGLU:-}"),
    ("STRATA_DF2_CTX_FUSE", "${STRATA_DF2_CTX_FUSE:-}"),
    ("STRATA_DF2_ATTN_V2", "${STRATA_DF2_ATTN_V2:-}"),
    ("STRATA_GFX906_MOE_PF_SOA64", "${STRATA_GFX906_MOE_PF_SOA64:-}"),
    ("STRATA_GFX906_HC_PF_I8", "${STRATA_GFX906_HC_PF_I8:-}"),
    ("STRATA_GFX906_HC_PF_I8_MIN_T", "${STRATA_GFX906_HC_PF_I8_MIN_T:-}"),
    ("STRATA_GFX906_QSA_SEL_PF", "${STRATA_GFX906_QSA_SEL_PF:-}"),
    ("STRATA_SELECT_TWO_PASS", "${STRATA_SELECT_TWO_PASS:-}"),
    ("STRATA_SELECT_TWO_PASS_CHECK", "${STRATA_SELECT_TWO_PASS_CHECK:-}"),
    ("STRATA_SELECT_TWO_PASS_MIN", "${STRATA_SELECT_TWO_PASS_MIN:-}"),
    ("STRATA_HIP_CONV_BOUNCE", "${STRATA_HIP_CONV_BOUNCE:-}"),
    ("STRATA_CKPT_COW", "${STRATA_CKPT_COW:-}"),
    ("STRATA_HIP_TTM_GUARD", "${STRATA_HIP_TTM_GUARD:-}"),
    ("STRATA_HIP_KV_TRIM_KEEP_MAPPED", "${STRATA_HIP_KV_TRIM_KEEP_MAPPED:-}"),
    ("STRATA_E12_DECODE", "${STRATA_E12_DECODE:-}"),
    ("STRATA_E12_DECODE_HOST_FP32", "${STRATA_E12_DECODE_HOST_FP32:-}"),
    ("STRATA_E12_DECODE_MIN_BLOCKS", "${STRATA_E12_DECODE_MIN_BLOCKS:-}"),
    ("STRATA_PF_ALIAS", "${STRATA_PF_ALIAS:-}"),
    ("STRATA_TILECERT_QSA", "${STRATA_TILECERT_QSA:-}"),
    ("STRATA_BATCH_DIRECT_SLOT", "${STRATA_BATCH_DIRECT_SLOT:-}"),
    ("STRATA_SLOT_IMG_CACHE", "${STRATA_SLOT_IMG_CACHE:-}"),
    ("STRATA_SLOT_MROPE", "${STRATA_SLOT_MROPE:-}"),
    ("STRATA_GFX906_MOE_PF_W4A4", "${STRATA_GFX906_MOE_PF_W4A4:-}"),
    ("STRATA_GFX906_DENSE_PF_W4A4", "${STRATA_GFX906_DENSE_PF_W4A4:-}"),
    ("STRATA_GFX906_DENSE_W4A4_BLK", "${STRATA_GFX906_DENSE_W4A4_BLK:-}"),
    ("STRATA_GFX906_R23_KARG", "${STRATA_GFX906_R23_KARG:-}"),
    ("STRATA_GFX906_R23_CODE", "${STRATA_GFX906_R23_CODE:-}"),
    ("STRATA_GFX906_R23_STATS", "${STRATA_GFX906_R23_STATS:-}"),
    ("STRATA_GFX906_R23_WIN_MIB", "${STRATA_GFX906_R23_WIN_MIB:-}"),
    ("STRATA_GFX906_R23_EAGER", "${STRATA_GFX906_R23_EAGER:-}"),
]:
    if _v:
        env[_k] = _v

cfg = {
    "exe": "$BUILD_DIR/strata",
    "args": args,
    "cwd": "$REPO_CTR",
    "tokenizer": "$PACK_CTR/tokenizer",
    "model_name": "$MODEL_NAME",
    "arch": "qwen4exp",
    "drafting": "auto" if "$ACTIVE_DRAFTER" == "dual" else "$ACTIVE_DRAFTER",
    "log": "$ENG_LOG_CTR",
    "host": "$HOST",
    "port": int("$PORT"),
    "backend": "hip",
    "env": env,
}
if "$ACTIVE_DRAFTER" == "off":
    cfg["mtp"] = False
if "$REASONING_CLOSE_RETRY" == "1":
    cfg["reasoning_close_retry"] = True
if "$DEFAULT_TEMP" and "$DEFAULT_TEMP" != "none":
    cfg["sampling"] = {"temperature": float("$DEFAULT_TEMP")}
if "$ACTIVE_VISION" == "cpu":
    cfg["args"].append("--vision")
    cfg["vision"] = {
        "exe": "$VISION_EXE_CTR",
        "mmproj": "$VISION_MMPROJ_CTR",
        "model": "$G1_CTR",
        "gpu": False,
        "threads": int("$VISION_THREADS"),
        "max_tokens": int("$VISION_MAX_TOKENS"),
    }
with open("$CFG_HOST", "w") as f:
    json.dump(cfg, f, indent=2)
PY

# Stop any prior Strata server (Qwen4 or Qwen3.8) cleanly so single-GPU VRAM & hugepages are fully freed first
stop_srv all
apply_hugepages

SRV_CMD=(
  docker exec -u "$(id -u):$(id -g)" -e HOME=/tmp
  -e "PYTHONPATH=${REPO_CTR}/terminal"
  -e "STRATA_EXACT_REPLY_CACHE=${EXACT_REPLY_CACHE}"
  -e "STRATA_BYTE_PREFIX_ALIGN=${BYTE_PREFIX_ALIGN}"
  -e "STRATA_RESTORE_REASONING=${RESTORE_REASONING}"
  -w "$REPO_CTR" "$CTR_NAME"
  "$VENV_PY" -m serve.server
  --engine strata --config "$CFG_CTR"
  --host "$HOST" --port "$PORT"
  --parallel "$PARALLEL"
)
if [[ -n "$API_KEY" ]]; then
  SRV_CMD+=(--api-key "$API_KEY")
fi

DRAFTER_DESC="$ACTIVE_DRAFTER"
if [[ "$ACTIVE_DRAFTER" == "dflash2" ]]; then
  DRAFTER_DESC="dflash2(head=${ACTIVE_DF2_HEAD},conf=${DRAFT_CONF},min_t=${DF2_MIN_T},skip=${DF2_LOOKUP_SKIP},shadow=${DF2_SHADOW_SKIP},attn=${DF2_ATTN_MODE},prob=${DF2_PROB},bypass=${DF2_BYPASS},log=${DF2_LOG_MIB}MiB)"
elif [[ "$ACTIVE_DRAFTER" == "dual" ]]; then
  DRAFTER_DESC="dual[df2<->mtp](rule=${DRAFT_RULE},df2_spec=${SPEC},mtp_spec=${DRAFT_MTP_SPEC},conf=${DRAFT_CONF},cost=${SPEC_COST},prob=${SPEC_PROB},bypass=${DF2_BYPASS},rt=$(basename "$MTP_CTR"))"
elif [[ "$ACTIVE_DRAFTER" == "mtp" ]]; then
  DRAFTER_DESC="mtp(rt=$(basename "$MTP_CTR"),cost=${SPEC_COST},prob=${SPEC_PROB}${SPEC_MIN_P:+,min_p=${SPEC_MIN_P}}${MTP_Q4:+,q4=${MTP_Q4}})"
fi
echo "Starting Qwen4-35B-A3B [preset=$PRESET model=$MODEL quant=$QUANT ple=$ACTIVE_PLE exp_ram=$EXPERT_RAM_MODE P=$PARALLEL ctx=$CTX kv=$KV_TYPE kv_res=$KV_RESIDENT pa_fast=$PA_FAST${TURBO_PREFILL:+ turbo_pf=$TURBO_PREFILL} drafter=$DRAFTER_DESC spec=$SPEC vision=$ACTIVE_VISION hc_q8_mode=$HC_Q8_MODE conv_ram=${CONV_CACHE_MIB}MiB/${CONV_CACHE_SLOTS}slots spill=${CONV_SPILL_MIB}MiB(persist=$CONV_SPILL_PERSIST,pool=$CONV_SPILL_SHARED_POOL,bucket=$(basename "$CONV_SPILL_DIR"))] on http://${HOST}:${PORT}"
if [[ "$DAEMON" == "1" ]]; then
  nohup "${SRV_CMD[@]}" > "$SRV_LOG_HOST" 2>&1 < /dev/null &
  echo $! > "$PID_HOST"
  for _ in $(seq 1 240); do
    if curl -fsS "http://${PROBE_HOST}:${PORT}/health" >/dev/null 2>&1; then
      echo "Ready on http://${HOST}:${PORT} (logs: $SRV_LOG_HOST / $ENG_LOG_HOST)"
      exit 0
    fi
    sleep 1
  done
  echo "Timed out waiting for /health; tailing logs:" >&2
  tail -n 30 "$SRV_LOG_HOST" >&2
  exit 1
else
  exec "${SRV_CMD[@]}"
fi
