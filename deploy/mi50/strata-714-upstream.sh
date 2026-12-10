#!/usr/bin/env bash
# =============================================================================
#  strata-714-upstream.sh — MI50 (gfx906) 上游 Strata 0.1.70+ 调优部署脚本
#
#  用法:
#    ./strata-714-upstream.sh                              # 前台启动（默认 solo: PARALLEL=1, iq3_s, 256K, FP16 KV流式32K）
#    ./strata-714-upstream.sh -d                           # 后台启动并等待 /health 就绪
#    ./strata-714-upstream.sh --preset agent-fp16 -d       # 4路纯零损 FP16 均衡档 (P=4, fp16, res=8K, Stage 13 多槽融合投机)
#    ./strata-714-upstream.sh --preset agent-compact -d    # 4路高专家槽甜点档 (P=4, k8t4, res=8K, GDN_STATE_FP16=1, Stage 13 多槽融合投机)
#    ./strata-714-upstream.sh --preset swarm -d            # 8路蜂群极限档 (P=8, k8t4, res=4K, GDN_STATE_FP16=1, C<=4融合投机/C>=5无缝自提交)
#    ./strata-714-upstream.sh --preset swarm12 -d          # 12路蜂群档 (P=12, k8t4, res=4K, GDN_STATE_FP16=1, DF2=0自提交)
#    ./strata-714-upstream.sh --preset swarm16 -d          # 16路蜂群极限档 (P=16, k8t4, res=4K, GDN_STATE_FP16=1, DF2=0自提交)
#    ./strata-714-upstream.sh -H 0.0.0.0 -d                # 局域网监听（推荐设置 API_KEY）
#    ./strata-714-upstream.sh stop | status | logs [engine] | build | perf-max | dpm-high
#
#  Stage 13 并发预设档位 (PRESET=... 或 --preset ... 或直接 PARALLEL=1..16):
#    solo            : PARALLEL=1,  KV_TYPE=fp16, KV_RESIDENT=32768, GDN_STATE_FP16=0  (默认: 单人满血零损 DFlash2, ~13,119 专家槽, C=1 ~94.8 tok/s)
#    agent-fp16      : PARALLEL=4,  KV_TYPE=fp16, KV_RESIDENT=8192,  GDN_STATE_FP16=0, BATCH_DF2=1 (日常4路纯零损 FP16 投机均衡档, C=2 115.4 / C=4 145.5 tok/s)
#    agent-compact   : PARALLEL=4,  KV_TYPE=k8t4, KV_RESIDENT=8192,  GDN_STATE_FP16=1, BATCH_DF2=1 (日常4路高专家槽投机甜点档, ~12,053 槽, C=2 112.8 / C=4 152.8 tok/s)
#    swarm / swarm8  : PARALLEL=8,  KV_TYPE=k8t4, KV_RESIDENT=4096,  GDN_STATE_FP16=1, BATCH_DF2=1 (MAX_NACT=4: C<=4融合投机 / C>=5自动降级零commit自提交, C=8 177.4 tok/s)
#    swarm12         : PARALLEL=12, KV_TYPE=k8t4, KV_RESIDENT=4096,  GDN_STATE_FP16=1, BATCH_DF2=0 (12路蜂群档, 原生16行宽窗口)
#    swarm16         : PARALLEL=16, KV_TYPE=k8t4, KV_RESIDENT=4096,  GDN_STATE_FP16=1, BATCH_DF2=0 (16路蜂群极限档, 原生16行宽窗口)
#
#  常用环境变量覆盖:
#    QUANT=iq3_s  CTX=262144  KV_TYPE=fp16|int8|k8t4|turbo4 (默认 fp16 零损 KV; k8t4/turbo4 为显式 opt-in 4-bit FWHT+Lloyd-Max KV)  KV_RESIDENT=32768  PORT=8081  HOST=127.0.0.1
#    DRAFTING=auto|dflash2|mtp (默认 auto: 优先 Strata 微调版 DFlash2 strata1 pack，其次原版 DFlash2，最后回退 MTP)
#    SPEC=8 (strata1 默认 8 -> 107-127+ tok/s 编程 / 110.9 tok/s @ 38.5K / 85.0 tok/s @ 108.6K)  DRAFT_CONF=0.50  SPEC_MIN_P=0.7
#    DF2_PROB=1 (选择器无损拒绝采样)  DF2_PROB_CONF=0.60  DF2_PROB_DT=1.0  DF2_MIN_T=2  DF2_LOOKUP_SKIP=8  DF2_HEAD=native (248K 全词表 + 省 213 MiB 显存 -> +109 专家槽)
#    EXPERT_PROFILE_SAVE=1 (#477: 周期/退出保存自适应热点专家画像到 /work/run/learned-expert-profile.bin，下次重启直接热启动)
#    POOL_WORKERS=18  AUX_CPUS=19,39  PLE_IO=ram  VRAM_RESERVE_MIB=656  CONV_CACHE_MIB=32768  CONV_CACHE_SLOTS=48  CONV_SPILL_MIB=204800  CONV_SPILL_PERSIST=1
#    REASONING_CLOSE_RETRY=1 (#1053: 未闭合 </think> 吐 EOS 时自动补 </think> 续写答案)  EXACT_REPLY_CACHE=1 (多轮 Agent 精确复用生成 token IDs 防 GDN 重读)  DEFAULT_TEMP=0.6 (合并 qwen4exp 0.6/0.95/20; 设 none 用 1.0)
#    VISION=cpu|off (默认 cpu: 0 显存占用, 20C Xeon 原生 AVX2 编码)  VISION_THREADS=18  VISION_MAX_TOKENS=1024  NR_HUGEPAGES=24200 (47.3 GiB 2MB 静态大页承载 CPU 专家池; 可设 keep 或自定义页数，start 时按需动态调整)
#    MI50_OC_PROFILE=ultra|balanced|stock (perf-max 时默认 ultra: 1850/1175MHz 275W 1050mV + FCLK=1278MHz)
#    Stage 11 默认零损解码 + 满速预填充档 (256K FP16-KV + 64行 SoA 248K lm_head + Wave64 DPP DFlash2 + RG=8 GDN + 原生 gfx906 v_dot2 HC 双核 + PREFILL_CPU_SHARE=auto):
#      KV_TYPE=fp16 PREFILL_CPU_SHARE=auto HEAD_SOA=1 GDN_RG8=1 HC_UPMIX=1 HC_DOWN_FUSE=1 GFX906_ATTN_F16=1 GR_SPLIT=1 GR_GFX906_BF16=3 FUSE_HEAD_GR=1 LFUSE=1 MMVQ_FAST=1 Q2_BITPLANE=1 TOPK_SPLIT=1
#      PROMPT_F16=1 GFX906_PROMPT_ATTN=1 PA_FAST=0 I8_TM=0 HIP_SWIGLU_FUSED=1 DENSE_I8=1 DENSE_I8_BLK=128 GDN_CHUNKED=1
#      SHORT_READ=128 PREFILL_STAGE_GRP=256 PREFILL_STAGED_SPARSE_EV=1 MMQ_TIER_SORT=1 IDLE_ADAPT_DRAIN=1 ADAPT_KMISS=2,4 PROMPT_TAIL=1 ADAPT_EVERY=8 ADAPT_SWAPS=48
#    显式 opt-in 开关: KV_TYPE=k8t4 (Stage 11.7 原生 gfx906 解码+预填充核: 省 61% KV RAM +247 槽, 114.5K NIAH PASS, 预填充仅 -2.4%)  GDN_STATE_FP16=1 (Track-2 激进实验: 动态缩放 FP16 GDN 状态, 36L Commit -24%~-45%, 114.5K NIAH PASS)  LOOKUP_CHAIN=8  PA_FAST=1  DETERMINISTIC=1
#    纯 FP16 预填充可选: DENSE_I8=0 (~850-920 tok/s, KL=0.000161); 全链路参考回退: BIT_EXACT=1 (关闭全部近似与重排核, 含 STRATA_BIT_EXACT=1)
#    DECODE_TIMING=0  PREFILL_TIMING=0
# =============================================================================
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-$HOME/mi50-rocm}"
CTR_NAME="${CTR_NAME:-strata714}"
IMAGE="${IMAGE:-mixa3607/rocm-gfx906:7.14-complete}"
MODELS_HOST="${MODELS_HOST:-$WORK_ROOT/models}"

# Pre-scan --preset / -P from CLI args so preset defaults apply before derived variables.
_prev=""
for _arg in "$@"; do
  if [[ "$_prev" == "--preset" ]]; then PRESET="$_arg"; _prev=""; continue; fi
  if [[ "$_prev" == "-P" || "$_prev" == "--parallel" ]]; then PARALLEL="$_arg"; _prev=""; continue; fi
  case "$_arg" in
    --preset=*) PRESET="${_arg#*=}" ;;
    --parallel=*) PARALLEL="${_arg#*=}" ;;
    --preset|-P|--parallel) _prev="$_arg" ;;
  esac
done

QUANT="${QUANT:-iq3_s}"
CTX_SET=0; [[ -n "${CTX:-}" ]] && CTX_SET=1
PRESET="${PRESET:-}"
PARALLEL_SET=0; [[ -n "${PARALLEL:-}" ]] && PARALLEL_SET=1
KV_TYPE_SET=0; [[ -n "${KV_TYPE:-}" ]] && KV_TYPE_SET=1
KV_RESIDENT_SET=0; [[ -n "${KV_RESIDENT:-}" ]] && KV_RESIDENT_SET=1
GDN_STATE_FP16_SET=0; [[ -n "${GDN_STATE_FP16:-}" ]] && GDN_STATE_FP16_SET=1
BATCH_DF2_SET=0; [[ -n "${BATCH_DF2:-}" ]] && BATCH_DF2_SET=1
BATCH_DF2_MAXX_SET=0; [[ -n "${BATCH_DF2_MAXX:-}" ]] && BATCH_DF2_MAXX_SET=1
BATCH_DF2_MAX_NACT_SET=0; [[ -n "${BATCH_DF2_MAX_NACT:-}" ]] && BATCH_DF2_MAX_NACT_SET=1

case "$PRESET" in
  ""|solo|default)
    PARALLEL="${PARALLEL:-1}"
    ;;
  agent-fp16|balanced-fp16)
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=4
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE=fp16
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=8192
    [[ "$GDN_STATE_FP16_SET" == "0" ]] && GDN_STATE_FP16=0
    [[ "$BATCH_DF2_SET" == "0" ]] && BATCH_DF2=1
    [[ "$BATCH_DF2_MAXX_SET" == "0" ]] && BATCH_DF2_MAXX=2
    [[ "$BATCH_DF2_MAX_NACT_SET" == "0" ]] && BATCH_DF2_MAX_NACT=4
    ;;
  agent-compact|balanced-compact|agent)
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=4
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE=k8t4
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=8192
    [[ "$GDN_STATE_FP16_SET" == "0" ]] && GDN_STATE_FP16=1
    [[ "$BATCH_DF2_SET" == "0" ]] && BATCH_DF2=1
    [[ "$BATCH_DF2_MAXX_SET" == "0" ]] && BATCH_DF2_MAXX=2
    [[ "$BATCH_DF2_MAX_NACT_SET" == "0" ]] && BATCH_DF2_MAX_NACT=4
    ;;
  swarm|swarm8)
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=8
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE=k8t4
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=4096
    [[ "$GDN_STATE_FP16_SET" == "0" ]] && GDN_STATE_FP16=1
    [[ "$BATCH_DF2_SET" == "0" ]] && BATCH_DF2=1
    [[ "$BATCH_DF2_MAXX_SET" == "0" ]] && BATCH_DF2_MAXX=2
    [[ "$BATCH_DF2_MAX_NACT_SET" == "0" ]] && BATCH_DF2_MAX_NACT=4
    ;;
  swarm12)
    [[ "$CTX_SET" == "0" ]] && CTX=131072
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=12
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE=k8t4
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=4096
    [[ "$GDN_STATE_FP16_SET" == "0" ]] && GDN_STATE_FP16=1
    [[ "$BATCH_DF2_SET" == "0" ]] && BATCH_DF2=0
    ;;
  swarm16)
    [[ "$CTX_SET" == "0" ]] && CTX=131072
    [[ "$PARALLEL_SET" == "0" ]] && PARALLEL=16
    [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE=k8t4
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=4096
    [[ "$GDN_STATE_FP16_SET" == "0" ]] && GDN_STATE_FP16=1
    [[ "$BATCH_DF2_SET" == "0" ]] && BATCH_DF2=0
    ;;
  *)
    echo "Unknown PRESET: $PRESET (valid: solo, agent-fp16, agent-compact, swarm, swarm12, swarm16)" >&2
    exit 1
    ;;
esac

# Smart defaults when PARALLEL>=2 is passed directly without PRESET
if [[ "$PARALLEL" -ge 5 ]]; then
  [[ "$KV_TYPE_SET" == "0" && -z "${KV_TYPE:-}" ]] && KV_TYPE=k8t4
  [[ "$KV_RESIDENT_SET" == "0" && -z "${KV_RESIDENT:-}" ]] && KV_RESIDENT=4096
  [[ "$GDN_STATE_FP16_SET" == "0" && -z "${GDN_STATE_FP16:-}" ]] && GDN_STATE_FP16=1
  if [[ "$PARALLEL" -le 8 ]]; then
    [[ "$BATCH_DF2_SET" == "0" && -z "${BATCH_DF2:-}" ]] && BATCH_DF2=1
    [[ "$BATCH_DF2_MAXX_SET" == "0" && -z "${BATCH_DF2_MAXX:-}" ]] && BATCH_DF2_MAXX=2
    [[ "$BATCH_DF2_MAX_NACT_SET" == "0" && -z "${BATCH_DF2_MAX_NACT:-}" ]] && BATCH_DF2_MAX_NACT=4
  else
    [[ "$BATCH_DF2_SET" == "0" && -z "${BATCH_DF2:-}" ]] && BATCH_DF2=0
  fi
elif [[ "$PARALLEL" -ge 2 ]]; then
  [[ "$KV_TYPE_SET" == "0" && -z "${KV_TYPE:-}" ]] && KV_TYPE=k8t4
  [[ "$KV_RESIDENT_SET" == "0" && -z "${KV_RESIDENT:-}" ]] && KV_RESIDENT=8192
  [[ "$GDN_STATE_FP16_SET" == "0" && -z "${GDN_STATE_FP16:-}" ]] && GDN_STATE_FP16=1
  [[ "$BATCH_DF2_SET" == "0" && -z "${BATCH_DF2:-}" ]] && BATCH_DF2=1
  [[ "$BATCH_DF2_MAXX_SET" == "0" && -z "${BATCH_DF2_MAXX:-}" ]] && BATCH_DF2_MAXX=2
  [[ "$BATCH_DF2_MAX_NACT_SET" == "0" && -z "${BATCH_DF2_MAX_NACT:-}" ]] && BATCH_DF2_MAX_NACT=4
fi

KV_TYPE="${KV_TYPE:-fp16}"
CTX="${CTX:-262144}"
KV_RESIDENT="${KV_RESIDENT:-32768}"

# Stage 12/13 multi-slot batch & fast cross-slot checkpoint/copy stack
BATCH_DF2="${BATCH_DF2:-0}"
BATCH_SELF_COMMIT="${BATCH_SELF_COMMIT:-1}"
BATCH_GDN_GROUPS="${BATCH_GDN_GROUPS:-1}"
BATCH_ATTN_ROWS="${BATCH_ATTN_ROWS:-1}"
QSA_SLOTS="${QSA_SLOTS:-1}"
BATCH_QSA_STREAM_OPT="${BATCH_QSA_STREAM_OPT:-1}"
CKPT_POOL="${CKPT_POOL:-1}"
CKPT_POOL_READY="${CKPT_POOL_READY:-4}"
SLOT_CKPT_MOVE="${SLOT_CKPT_MOVE:-1}"
SLOT_COPY_DIRECT="${SLOT_COPY_DIRECT:-1}"
SLOT_COPY_BATCHSYNC="${SLOT_COPY_BATCHSYNC:-1}"
PORT="${PORT:-8081}"
HOST="${HOST:-127.0.0.1}"
API_KEY="${API_KEY:-}"
POOL_WORKERS="${POOL_WORKERS:-18}"
AUX_CPUS="${AUX_CPUS:-19,39}"
PLE_IO="${PLE_IO:-ram}"
DRAFTING="${DRAFTING:-auto}"
DF2_TUNED_HOST="$WORK_ROOT/Strata-data/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack"
DF2_TUNED_CTR="/work/Strata-data/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack"
DF2_STOCK_HOST="$WORK_ROOT/Strata-data/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack"
DF2_STOCK_CTR="/work/Strata-data/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack"
DF2_IS_TUNED=0
if [[ -z "${DF2_PACK_HOST:-}" ]]; then
  if [[ -f "$DF2_TUNED_HOST" ]]; then
    DF2_PACK_HOST="$DF2_TUNED_HOST"
    DF2_PACK_CTR="${DF2_PACK_CTR:-$DF2_TUNED_CTR}"
    DF2_IS_TUNED=1
  else
    DF2_PACK_HOST="$DF2_STOCK_HOST"
    DF2_PACK_CTR="${DF2_PACK_CTR:-$DF2_STOCK_CTR}"
  fi
else
  DF2_PACK_CTR="${DF2_PACK_CTR:-/work/Strata-data/dflash2/$(basename "$DF2_PACK_HOST")}"
  [[ "$DF2_PACK_HOST" == *"strata1"* ]] && DF2_IS_TUNED=1
fi
if [[ "$DRAFTING" == "auto" ]]; then
  if [[ -f "$DF2_PACK_HOST" ]]; then
    DRAFTING="dflash2"
  else
    DRAFTING="mtp"
  fi
fi
if [[ "$DRAFTING" == "dflash2" ]]; then
  if [[ "$DF2_IS_TUNED" == "1" ]]; then
    SPEC="${SPEC:-8}"
  else
    SPEC="${SPEC:-6}"
  fi
  DRAFT_CONF="${DRAFT_CONF:-0.50}"
  SH_STREAM="${SH_STREAM:-0}"
else
  SPEC="${SPEC:-4}"
  DRAFT_CONF="${DRAFT_CONF:-0.50}"
  SH_STREAM="${SH_STREAM:-1}"
fi
SPEC_MIN_P="${SPEC_MIN_P:-0.7}"
VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-656}"
CONV_CACHE_MIB="${CONV_CACHE_MIB:-32768}"
CONV_CACHE_SLOTS="${CONV_CACHE_SLOTS:-48}"
CONV_SPILL_MIB="${CONV_SPILL_MIB:-204800}"
CONV_SPILL_POOL_ROOT="${CONV_SPILL_POOL_ROOT:-/work/Strata-data/conversation-spill-pool}"
CONV_SPILL_SHARED_POOL="${CONV_SPILL_SHARED_POOL:-1}"
CONV_SPILL_DIR="${CONV_SPILL_DIR:-${CONV_SPILL_POOL_ROOT}/qwen38-${QUANT}}"
CONV_SPILL_PERSIST="${CONV_SPILL_PERSIST:-1}"
REASONING_CLOSE_RETRY="${REASONING_CLOSE_RETRY:-1}"
EXACT_REPLY_CACHE="${EXACT_REPLY_CACHE:-1}"
DEFAULT_TEMP="${DEFAULT_TEMP:-0.6}"
MODEL_ARCH="${MODEL_ARCH:-qwen4exp}"
VISION="${VISION:-cpu}"
VISION_EXE_CTR="${VISION_EXE_CTR:-/work/Strata/build-vision/bin/strata-vision}"
VISION_MMPROJ_HOST="${VISION_MMPROJ_HOST:-$MODELS_HOST/mmproj-Qwen3.8-Flash-Next-BF16.gguf}"
VISION_MMPROJ_CTR="${VISION_MMPROJ_CTR:-/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf}"
VISION_THREADS="${VISION_THREADS:-18}"
VISION_MAX_TOKENS="${VISION_MAX_TOKENS:-1024}"
MODEL_ID="${MODEL_ID:-qwen3.8-flash}"

BIT_EXACT="${BIT_EXACT:-0}"
GFX906_ATTN_F16="${GFX906_ATTN_F16:-1}"
ATTN_DOT2="${ATTN_DOT2:-2}"
GDN_HEAD="${GDN_HEAD:-1}"
GDN_PP="${GDN_PP:-2}"
SELECT_SIMT="${SELECT_SIMT:-2}"
HIP_SWIGLU_FUSED="${HIP_SWIGLU_FUSED:-1}"
PROMPT_F16="${PROMPT_F16:-1}"
GFX906_PROMPT_ATTN="${GFX906_PROMPT_ATTN:-1}"
I8_TM="${I8_TM:-0}"
DENSE_I8="${DENSE_I8:-1}"
DENSE_I8_BLK="${DENSE_I8_BLK:-128}"
DENSE_I8_ROT_BLOCK="${DENSE_I8_ROT_BLOCK:-256}"
DENSE_I8_ROT64="${DENSE_I8_ROT64:-0}"
DENSE_I8_UPMIX="${DENSE_I8_UPMIX:-0}"
DENSE_I8_MIN_N="${DENSE_I8_MIN_N:-512}"
DENSE_I8_SLICE_MIB="${DENSE_I8_SLICE_MIB:-64}"
DENSE_I8_SKIP_K="${DENSE_I8_SKIP_K:-}"
HC_Q8="${HC_Q8:-0}"
HC_Q8_GFX906="${HC_Q8_GFX906:-1}"
GR_GFX906_BF16="${GR_GFX906_BF16:-3}"
QFUSE="${QFUSE:-1}"
NORM_ROPE="${NORM_ROPE:-1}"
DF_PLE="${DF_PLE:-1}"
MMVQ_FAST="${MMVQ_FAST:-1}"
PA_FAST="${PA_FAST:-0}"
GDN_CHUNKED="${GDN_CHUNKED:-1}"
GR_SPLIT="${GR_SPLIT:-1}"
GR_DOWN_ROWS="${GR_DOWN_ROWS:-1}"
LFUSE="${LFUSE:-1}"
VERIFY_QDEDUP="${VERIFY_QDEDUP:-1}"
HEAD_MIX_MULTI="${HEAD_MIX_MULTI:-1}"
TSUM="${TSUM:-1}"
SMALL_UNR="${SMALL_UNR:-3}"
SCORES_THREAD="${SCORES_THREAD:-1}"
TOPK_SAMPLE="${TOPK_SAMPLE:-1}"
TOPK_SPLIT="${TOPK_SPLIT:-1}"
GDN_CONVL2="${GDN_CONVL2:-1}"
GDN_NOY="${GDN_NOY:-1}"
CVEC_FUSE="${CVEC_FUSE:-1}"
PLE_BATCH="${PLE_BATCH:-1}"
ATTN_MERGE_V2="${ATTN_MERGE_V2:-1}"
EXPERT_PROFILE_SAVE="${EXPERT_PROFILE_SAVE:-1}"
IQ_MT_MIN="${IQ_MT_MIN:-1}"
IQ256_GATHER="${IQ256_GATHER:-1}"
Q2_BITPLANE="${Q2_BITPLANE:-1}"
ARENA_RAM_WAIT_S="${ARENA_RAM_WAIT_S:-0}"
NR_HUGEPAGES_SET=0; [[ -n "${NR_HUGEPAGES:-}" ]] && NR_HUGEPAGES_SET=1
NR_HUGEPAGES="${NR_HUGEPAGES:-24200}"
PERF_MAX_HUGEPAGES="${PERF_MAX_HUGEPAGES:-0}"
FUSE_HITS="${FUSE_HITS:-1}"
FUSE_WAIT="${FUSE_WAIT:-1}"
FUSE_HEAD_GR="${FUSE_HEAD_GR:-1}"
SHORT_READ="${SHORT_READ:-128}"
PREFILL_STAGE_GRP="${PREFILL_STAGE_GRP:-256}"
PREFILL_STAGED_SPARSE_EV="${PREFILL_STAGED_SPARSE_EV:-1}"
MMQ_TIER_SORT="${MMQ_TIER_SORT:-1}"
PREFILL_CPU_SHARE="${PREFILL_CPU_SHARE:-auto}"
HEAD_SOA="${HEAD_SOA:-1}"
GDN_RG8="${GDN_RG8:-1}"
HC_UPMIX="${HC_UPMIX:-1}"
HC_DOWN_FUSE="${HC_DOWN_FUSE:-1}"
GDN_STATE_FP16="${GDN_STATE_FP16:-0}"
IDLE_ADAPT_DRAIN="${IDLE_ADAPT_DRAIN:-1}"
ADAPT_KMISS="${ADAPT_KMISS:-2,4}"
PROMPT_TAIL="${PROMPT_TAIL:-1}"
ADAPT_EVERY="${ADAPT_EVERY:-8}"
ADAPT_SWAPS="${ADAPT_SWAPS:-48}"
DF2_FORK="${DF2_FORK:-0}"
DF2_PRIO="${DF2_PRIO:-0}"
DF2_PROB="${DF2_PROB:-1}"
DF2_PROB_CONF="${DF2_PROB_CONF:-0.60}"
DF2_PROB_DT="${DF2_PROB_DT:-1.0}"
DF2_MIN_T="${DF2_MIN_T:-2}"
DF2_LOOKUP_SKIP="${DF2_LOOKUP_SKIP:-8}"
DF2_HEAD="${DF2_HEAD:-native}"
MI50_OC_PROFILE="${MI50_OC_PROFILE:-ultra}"
AMDGPU_IRQ_CPUS="${AMDGPU_IRQ_CPUS:-19,39}"
DECODE_TIMING="${DECODE_TIMING:-0}"
PREFILL_TIMING="${PREFILL_TIMING:-0}"
DF2_PROFILE="${DF2_PROFILE:-0}"
DF2_GEMM4="${DF2_GEMM4:-}"
EXP_NT8="${EXP_NT8:-}"
GFX906_DOWN20_MULTI="${GFX906_DOWN20_MULTI:-}"
LOOKUP_CHAIN="${LOOKUP_CHAIN:-}"
DETERMINISTIC="${DETERMINISTIC:-0}"
ROCBLAS_TABLE="${ROCBLAS_TABLE:-/work/Strata/terminal/tools/hip/gfx906-rocblas-5.5.0.cd957402309.txt}"

if [[ "$BIT_EXACT" == "1" ]]; then
  [[ "$KV_TYPE_SET" == "0" ]] && KV_TYPE="fp16"
  GFX906_ATTN_F16=0
  PROMPT_F16=0
  GFX906_PROMPT_ATTN=0
  I8_TM=4
  HIP_SWIGLU_FUSED=0
  DENSE_I8=0
  HC_Q8=0
  MMVQ_FAST=0
  PA_FAST=0
  GDN_CHUNKED=0
  GR_SPLIT=0
  GR_GFX906_BF16=0
  GR_DOWN_ROWS=0
  FUSE_HEAD_GR=0
  PREFILL_STAGE_GRP=32
  PREFILL_STAGED_SPARSE_EV=0
  MMQ_TIER_SORT=0
  Q2_BITPLANE=0
  ATTN_DOT2=0
  TOPK_SPLIT=0
  PREFILL_CPU_SHARE=0
  HEAD_SOA=0
  GDN_RG8=0
  HC_UPMIX=0
  HC_DOWN_FUSE=0
  GDN_STATE_FP16=0
fi

RUN_DIR="$WORK_ROOT/run"
mkdir -p "$RUN_DIR"
CFG_HOST="$RUN_DIR/strata-upstream.cfg.json"
CFG_CTR="/work/run/strata-upstream.cfg.json"
SRV_LOG="$RUN_DIR/server.log"
ENG_LOG_CTR="/work/run/engine.log"
ENG_LOG_HOST="$RUN_DIR/engine.log"

ensure_container() {
  if ! docker ps --format '{{.Names}}' | grep -qx "$CTR_NAME"; then
    local render_gid
    render_gid=$(getent group render | cut -d: -f3)
    docker rm -f "$CTR_NAME" >/dev/null 2>&1 || true
    docker run -d --name "$CTR_NAME" --network host --restart unless-stopped \
      --device=/dev/kfd --device=/dev/dri --group-add video --group-add "$render_gid" \
      --ipc=host --shm-size=16g --security-opt seccomp=unconfined \
      -v "$WORK_ROOT:/work" -v "$MODELS_HOST:/models:ro" \
      "$IMAGE" sleep infinity >/dev/null
    echo "Started container $CTR_NAME (render GID=$render_gid)"
  fi
}

stop_srv() {
  local pat='[s]erve\.server|build-(714|q4lite-mi50)/strata[[:space:]]+--serve|build-vision/bin/[s]trata-vision'
  docker exec "$CTR_NAME" pkill -TERM -f '[s]erve\.server' >/dev/null 2>&1 || true
  docker exec "$CTR_NAME" pkill -TERM -f 'build-(714|q4lite-mi50)/strata[[:space:]]+--serve' >/dev/null 2>&1 || true
  for _ in $(seq 1 20); do
    if ! docker exec "$CTR_NAME" pgrep -f "$pat" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
  if docker exec "$CTR_NAME" pgrep -f "$pat" >/dev/null 2>&1; then
    docker exec "$CTR_NAME" pkill -KILL -f '[s]erve\.server' >/dev/null 2>&1 || true
    docker exec "$CTR_NAME" pkill -KILL -f 'build-(714|q4lite-mi50)/strata[[:space:]]+--serve' >/dev/null 2>&1 || true
    docker exec "$CTR_NAME" pkill -KILL -f 'build-vision/bin/[s]trata-vision' >/dev/null 2>&1 || true
    sleep 1
  fi
  echo "Stopped Strata server (if running)."
}

write_cfg() {
  local gguf_dir="/models/Qwen3.8-Flash-Next-GSQ-RCO-GGUF-IQ3_S/IQ3_S"
  local s1="$gguf_dir/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
  local s2="$gguf_dir/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
  local learned_prof_host="$RUN_DIR/learned-expert-profile.bin"
  local learned_prof_ctr="/work/run/learned-expert-profile.bin"
  local prof_ctr="/work/Strata/terminal/data/expert-profile.bin"
  if [[ "$EXPERT_PROFILE_SAVE" == "1" && -s "$learned_prof_host" ]]; then
    prof_ctr="$learned_prof_ctr"
  fi
  python3 - "$CFG_HOST" << PYEOF
import json, sys
cfg = {
  "exe": "/work/Strata/build-714/strata",
  "args": [
    "--pack", "/work/Strata-data/packs/${QUANT}",
    "--native", "${s1}",
    "--ple-gguf", "${s2}",
    "--expert-profile", "${prof_ctr}",
    "--expert-cache", "auto",
    "--prefill", "auto",
    "--max-context", "${CTX}",
    "--kv", "${KV_TYPE}",
    "--kv-resident", "${KV_RESIDENT}",
    "--pool-workers", "${POOL_WORKERS}",
    "--aux-cpus", "${AUX_CPUS}",
    "--ple-io", "${PLE_IO}",
    "--pcie-frac", "1" if "${DETERMINISTIC}" == "1" else "0",
    "--vram-reserve-mib", "${VRAM_RESERVE_MIB}",
    "--conversation-cache-mib", "${CONV_CACHE_MIB}",
    "--conversation-cache-slots", "${CONV_CACHE_SLOTS}",
    "--conversation-spill-mib", "${CONV_SPILL_MIB}",
    "--conversation-spill-dir", "${CONV_SPILL_DIR}",
    "--short-read", "${SHORT_READ}",
  ],
  "cwd": "/work/Strata",
  "tokenizer": "/work/Strata-data/packs/${QUANT}/tokenizer",
  "model_name": "${MODEL_ID}",
  "arch": "${MODEL_ARCH}",
  "log": "${ENG_LOG_CTR}",
  "host": "${HOST}",
  "port": int("${PORT}"),
  "backend": "hip",
  "env": {
    "STRATA_PREFILL_CPU_SHARE": "${PREFILL_CPU_SHARE}",
    "STRATA_HEAD_SOA": "${HEAD_SOA}",
    "STRATA_GDN_RG8": "${GDN_RG8}",
    "STRATA_HC_UPMIX": "${HC_UPMIX}",
    "STRATA_HC_DOWN_FUSE": "${HC_DOWN_FUSE}",
    "STRATA_GDN_STATE_FP16": "${GDN_STATE_FP16}",
    "STRATA_ROUTE_TAIL_SKIP": "0",
    "STRATA_ADAPT_OVERLAP": "0",
    "STRATA_NAN_GUARD": "1",
    "STRATA_ARENA_RAM_WAIT_S": "${ARENA_RAM_WAIT_S}",
    "STRATA_SH_STREAM": "${SH_STREAM}",
    "STRATA_HIP_PROMPT_F16": "${PROMPT_F16}",
    "STRATA_GFX906_PROMPT_ATTN": "${GFX906_PROMPT_ATTN}",
    "STRATA_GFX906_ATTN_QUERY_SWIZZLE": "1",
    "STRATA_GFX906_ATTN_REDUCE12": "1",
    "STRATA_GFX906_ATTN_F16": "${GFX906_ATTN_F16}",
    "STRATA_GFX906_ATTN_DOT2": "${ATTN_DOT2}",
    "STRATA_GDN_HEAD": "${GDN_HEAD}",
    "STRATA_GDN_PP": "${GDN_PP}",
    "STRATA_SELECT_SIMT": "${SELECT_SIMT}",
    "STRATA_ROCBLAS_TUNING": "${ROCBLAS_TABLE}",
    "STRATA_HIP_SWIGLU_FUSED": "${HIP_SWIGLU_FUSED}",
    "STRATA_HC_Q8": "${HC_Q8}",
    "STRATA_HC_Q8_GFX906": "${HC_Q8_GFX906}",
    "STRATA_GR_GFX906_BF16": "${GR_GFX906_BF16}",
    "STRATA_QFUSE": "${QFUSE}",
    "STRATA_NORM_ROPE": "${NORM_ROPE}",
    "STRATA_DF_PLE": "${DF_PLE}",
    "STRATA_MMVQ_FAST": "${MMVQ_FAST}",
    "STRATA_PA_FAST": "${PA_FAST}",
    "STRATA_GDN_CHUNKED": "${GDN_CHUNKED}",
    "STRATA_GR_SPLIT": "${GR_SPLIT}",
    "STRATA_GR_DOWN_ROWS": "${GR_DOWN_ROWS}",
    "STRATA_LFUSE": "${LFUSE}",
    "STRATA_VERIFY_QDEDUP": "${VERIFY_QDEDUP}",
    "STRATA_HEAD_MIX_MULTI": "${HEAD_MIX_MULTI}",
    "STRATA_TSUM": "${TSUM}",
    "STRATA_SMALL_UNR": "${SMALL_UNR}",
    "STRATA_SCORES_THREAD": "${SCORES_THREAD}",
    "STRATA_TOPK_SAMPLE": "${TOPK_SAMPLE}",
    "STRATA_TOPK_SPLIT": "${TOPK_SPLIT}",
    "STRATA_GDN_CONVL2": "${GDN_CONVL2}",
    "STRATA_GDN_NOY": "${GDN_NOY}",
    "STRATA_CVEC_FUSE": "${CVEC_FUSE}",
    "STRATA_PLE_BATCH": "${PLE_BATCH}",
    "STRATA_ATTN_MERGE_V2": "${ATTN_MERGE_V2}",
    "STRATA_IQ_MT_MIN": "${IQ_MT_MIN}",
    "STRATA_IQ256_GATHER": "${IQ256_GATHER}",
    "STRATA_Q2_BITPLANE": "${Q2_BITPLANE}",
    "STRATA_FUSE_HITS": "${FUSE_HITS}",
    "STRATA_FUSE_WAIT": "${FUSE_WAIT}",
    "STRATA_FUSE_HEAD_GR": "${FUSE_HEAD_GR}",
    "STRATA_PREFILL_STAGE_GRP": "${PREFILL_STAGE_GRP}",
    "STRATA_PREFILL_STAGED_SPARSE_EV": "${PREFILL_STAGED_SPARSE_EV}",
    "STRATA_MMQ_TIER_SORT": "${MMQ_TIER_SORT}",
    "STRATA_IDLE_ADAPT_DRAIN": "${IDLE_ADAPT_DRAIN}",
    "STRATA_PROMPT_TAIL": "${PROMPT_TAIL}",
    "STRATA_DF2_FORK": "${DF2_FORK}",
    "STRATA_DF2_PRIO": "${DF2_PRIO}",
    "STRATA_DF2_PROB": "${DF2_PROB}",
    "STRATA_DF2_PROB_CONF": "${DF2_PROB_CONF}",
    "STRATA_DF2_PROB_DT": "${DF2_PROB_DT}",
    "STRATA_DF2_MIN_T": "${DF2_MIN_T}",
    "STRATA_DF2_LOOKUP_SKIP": "${DF2_LOOKUP_SKIP}",
    "STRATA_CKPT_POOL": "${CKPT_POOL}",
    "STRATA_CKPT_POOL_READY": "${CKPT_POOL_READY}",
    "STRATA_SLOT_CKPT_MOVE": "${SLOT_CKPT_MOVE}",
    "STRATA_SLOT_COPY_DIRECT": "${SLOT_COPY_DIRECT}",
    "STRATA_SLOT_COPY_BATCHSYNC": "${SLOT_COPY_BATCHSYNC}",
  }
}
if int("${PARALLEL}") >= 2:
  cfg["args"].extend(["--batch", "${PARALLEL}"])
  cfg["env"].update({
    "STRATA_BATCH_DF2": "${BATCH_DF2}",
    "STRATA_BATCH_SELF_COMMIT": "${BATCH_SELF_COMMIT}",
    "STRATA_BATCH_GDN_GROUPS": "${BATCH_GDN_GROUPS}",
    "STRATA_BATCH_ATTN_ROWS": "${BATCH_ATTN_ROWS}",
    "STRATA_QSA_SLOTS": "${QSA_SLOTS}",
    "STRATA_BATCH_QSA_STREAM_OPT": "${BATCH_QSA_STREAM_OPT}",
  })
  for _k, _v in [
    ("STRATA_BATCH_DF2_MAXX", "${BATCH_DF2_MAXX:-}"),
    ("STRATA_BATCH_DF2_FIXED", "${BATCH_DF2_FIXED:-}"),
    ("STRATA_BATCH_DF2_CONF", "${BATCH_DF2_CONF:-}"),
    ("STRATA_BATCH_DF2_MAX_NACT", "${BATCH_DF2_MAX_NACT:-}"),
    ("STRATA_BATCH_DF2_WIN_CAP", "${BATCH_DF2_WIN_CAP:-}"),
    ("STRATA_BATCH_DF2_FUSED", "${BATCH_DF2_FUSED:-}"),
    ("STRATA_DF2_BATCH_DBG", "${DF2_BATCH_DBG:-}"),
    ("STRATA_DF2_BATCH_GEMM", "${DF2_BATCH_GEMM:-}"),
    ("STRATA_DF2_BATCH_SLIM", "${DF2_BATCH_SLIM:-}"),
  ]:
    if _v:
      cfg["env"][_k] = _v
if "${VERIFY_PROFILE:-}" == "1":
  cfg["env"]["STRATA_VERIFY_PROFILE"] = "1"
if "${BIT_EXACT}" == "1":
  cfg["env"]["STRATA_BIT_EXACT"] = "1"
if "${EXPERT_PROFILE_SAVE}" == "1":
  cfg["args"].extend(["--expert-profile-save", "${learned_prof_ctr}"])
if "${DF2_HEAD}":
  cfg["env"]["STRATA_DF2_HEAD"] = "${DF2_HEAD}"
if "${CONV_SPILL_PERSIST}" == "1":
  cfg["args"].append("--conversation-spill-persist")
if "${CONV_SPILL_SHARED_POOL}" == "1" and "${CONV_SPILL_PERSIST}" == "1" and "${CONV_SPILL_MIB}" not in ("", "0"):
  cfg["env"]["STRATA_SPILL_POOL_ROOT"] = "${CONV_SPILL_POOL_ROOT}"
if "${REASONING_CLOSE_RETRY}" == "1":
  cfg["reasoning_close_retry"] = True
if "${DEFAULT_TEMP}" and "${DEFAULT_TEMP}" != "none":
  cfg["sampling"] = {"temperature": float("${DEFAULT_TEMP}")}
if "${VISION}" == "cpu" and "${VISION_MMPROJ_HOST}":
  import os
  if os.path.isfile("${VISION_MMPROJ_HOST}"):
    cfg["args"].append("--vision")
    cfg["vision"] = {
      "exe": "${VISION_EXE_CTR}",
      "mmproj": "${VISION_MMPROJ_CTR}",
      "model": "${s1}",
      "gpu": False,
      "threads": int("${VISION_THREADS}"),
      "max_tokens": int("${VISION_MAX_TOKENS}"),
    }
if "${DRAFTING}" == "dflash2":
  cfg["drafting"] = "dflash2"
  cfg["args"].extend(["--mtp-draft-vocab", "/work/Strata-data/mtp/rt/draft_vocab.bin"])
  cfg["user_args"] = [
    "--draft-model", "${DF2_PACK_CTR}",
    "--spec", "${SPEC}",
    "--draft-conf", "${DRAFT_CONF}",
  ]
else:
  cfg["drafting"] = "mtp"
  cfg["args"].extend(["--mtp", "/work/Strata-data/mtp/rt", "--spec", "${SPEC}", "--spec-min-p", "${SPEC_MIN_P}"])
if "${I8_TM}" != "0":
  cfg["env"]["STRATA_I8_TM"] = "${I8_TM}"
if "${DENSE_I8}" == "1":
  cfg["env"].update({
    "STRATA_DENSE_I8": "1",
    "STRATA_DENSE_I8_BLK": "${DENSE_I8_BLK}",
    "STRATA_DENSE_I8_ROT": "1",
    "STRATA_DENSE_I8_QV2": "1",
    "STRATA_DENSE_I8_ROT64": "${DENSE_I8_ROT64}",
    "STRATA_DENSE_I8_ROT_BLOCK": "${DENSE_I8_ROT_BLOCK}",
    "STRATA_DENSE_I8_F32O": "1",
    "STRATA_DENSE_I8_UPMIX": "${DENSE_I8_UPMIX}",
    "STRATA_DENSE_I8_MIN_N": "${DENSE_I8_MIN_N}",
    "STRATA_DENSE_I8_SLICE_MIB": "${DENSE_I8_SLICE_MIB}",
  })
  if "${DENSE_I8_SKIP_K}":
    cfg["env"]["STRATA_DENSE_I8_SKIP_K"] = "${DENSE_I8_SKIP_K}"
if "${DECODE_TIMING}" == "1":
  cfg["env"]["STRATA_DECODE_TIMING"] = "1"
  cfg["env"]["STRATA_VERIFY_PROFILE"] = "1"
if "${PREFILL_TIMING}" == "1":
  cfg["env"]["STRATA_PREFILL_TIMING"] = "1"
if "${DF2_PROFILE}" == "1":
  cfg["env"]["STRATA_DF2_PROFILE"] = "1"
if "${DF2_GEMM4}":
  cfg["env"]["STRATA_DF2_GEMM4"] = "${DF2_GEMM4}"
if "${EXP_NT8}":
  cfg["env"]["STRATA_EXP_NT8"] = "${EXP_NT8}"
if "${GFX906_DOWN20_MULTI}":
  cfg["env"]["STRATA_GFX906_DOWN20_MULTI"] = "${GFX906_DOWN20_MULTI}"
if "${LOOKUP_CHAIN}":
  cfg["args"].extend(["--lookup-chain", "${LOOKUP_CHAIN}"])
if "${DETERMINISTIC}" == "1":
  cfg["args"].append("--deterministic")
  cfg["env"]["STRATA_DETERMINISTIC"] = "1"
  cfg["env"]["STRATA_SPEC_FIXED"] = "1"
if "${ADAPT_KMISS}":
  cfg["env"]["STRATA_ADAPT_KMISS"] = "${ADAPT_KMISS}"
if "${ADAPT_EVERY}":
  cfg["args"].extend(["--adapt-every", "${ADAPT_EVERY}"])
if "${ADAPT_SWAPS}":
  cfg["args"].extend(["--adapt-swaps", "${ADAPT_SWAPS}"])
if "${API_KEY}":
  cfg["api_key"] = "${API_KEY}"
json.dump(cfg, open(sys.argv[1], "w"), indent=2)
PYEOF
}

CMD="start"
DETACH=0
LOG_TARGET=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    start|stop|status|logs|build|dpm-high|perf-max|write-cfg) CMD="$1"; shift ;;
    -d) DETACH=1; shift ;;
    -H) HOST="$2"; shift 2 ;;
    -p) PORT="$2"; shift 2 ;;
    -q) QUANT="$2"; shift 2 ;;
    -c) CTX="$2"; shift 2 ;;
    --preset) PRESET="$2"; shift 2 ;;
    --preset=*) PRESET="${1#*=}"; shift ;;
    -P|--parallel) PARALLEL="$2"; shift 2 ;;
    --parallel=*) PARALLEL="${1#*=}"; shift ;;
    --nr-hugepages) NR_HUGEPAGES="$2"; NR_HUGEPAGES_SET=1; shift 2 ;;
    --nr-hugepages=*) NR_HUGEPAGES="${1#*=}"; NR_HUGEPAGES_SET=1; shift ;;
    engine) LOG_TARGET="engine"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

case "$CMD" in
  write-cfg)
    write_cfg
    echo "Wrote $CFG_HOST"
    ;;
  stop)
    stop_srv
    ;;
  status)
    echo -n "GPU DPM: "; cat /sys/class/drm/card0/device/power_dpm_force_performance_level 2>/dev/null || echo "n/a"
    echo -n "GPU Clocks: "
    printf "sclk=%s mclk=%s fclk=%s\n" \
      "$(tail -n 1 /sys/class/drm/card0/device/pp_dpm_sclk 2>/dev/null | awk '{print $2}')" \
      "$(grep '\*' /sys/class/drm/card0/device/pp_dpm_mclk 2>/dev/null | awk '{print $2}')" \
      "$(grep '\*' /sys/class/drm/card0/device/pp_dpm_fclk 2>/dev/null | awk '{print $2}')"
    echo -n "CPU Gov: "; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "n/a"
    echo -n "HugePages (2MB): "; awk '/HugePages_Total|HugePages_Free/{printf "%s %s  ", $1, $2}' /proc/meminfo 2>/dev/null; echo ""
    echo -n "RAS UMC ECC: "; tr '\n' ' ' < /sys/class/drm/card0/device/ras/umc_err_count 2>/dev/null || echo "n/a"; echo ""
    if curl -fsS "http://127.0.0.1:$PORT/health" 2>/dev/null; then
      echo ""
      echo "Strata server UP on $HOST:$PORT"
    else
      echo "Strata server NOT responding on port $PORT"
      exit 1
    fi
    ;;
  logs)
    if [[ "$LOG_TARGET" == "engine" ]]; then
      tail -f "$ENG_LOG_HOST"
    else
      tail -f "$SRV_LOG"
    fi
    ;;
  dpm-high)
    echo high | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level >/dev/null
    echo "MI50 DPM forced to high (1725 MHz sclk / 1000 MHz mclk)."
    ;;
  perf-max)
    SUDO=""
    [[ $EUID -ne 0 ]] && SUDO="sudo"
    # 1. CPU performance governor on all logical CPUs
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
      echo performance | $SUDO tee "$g" >/dev/null
    done
    # 2. Pin amdgpu IRQ off the CPU expert worker cores (0..18) onto dedicated Core 19
    IRQ=$(awk '/amdgpu/{gsub(/:/,"",$1); print $1; exit}' /proc/interrupts 2>/dev/null || true)
    if [[ -n "$IRQ" && -w "/proc/irq/$IRQ/smp_affinity_list" || -n "$SUDO" && -n "$IRQ" ]]; then
      echo "$AMDGPU_IRQ_CPUS" | $SUDO tee "/proc/irq/$IRQ/smp_affinity_list" >/dev/null || true
    fi
    # 3. Disable PCIe ASPM L1 along MI50 bridge chain & raise MaxReadReq 512 -> 4096 B
    GPU_BDF=$(basename "$(readlink -f /sys/class/drm/card0/device)" 2>/dev/null || true)
    if [[ -n "$GPU_BDF" ]] && command -v setpci >/dev/null 2>&1; then
      DEV_PATH=$(readlink -f /sys/class/drm/card0/device)
      while [[ "$(basename "$DEV_PATH")" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$ ]]; do
        BDF=$(basename "$DEV_PATH")
        OLD_LC=$($SUDO setpci -s "$BDF" CAP_EXP+10.b 2>/dev/null || true)
        if [[ -n "$OLD_LC" ]]; then
          NEW_LC=$(printf "%02x" $(( 0x$OLD_LC & 0xfc )))
          $SUDO setpci -s "$BDF" CAP_EXP+10.b="$NEW_LC" 2>/dev/null || true
        fi
        DEV_PATH=$(dirname "$DEV_PATH")
      done
      OLD_DC=$($SUDO setpci -s "$GPU_BDF" CAP_EXP+08.w 2>/dev/null || true)
      if [[ -n "$OLD_DC" ]]; then
        NEW_DC=$(printf "%04x" $(( (0x$OLD_DC & 0x8fff) | 0x5000 )))
        $SUDO setpci -s "$GPU_BDF" CAP_EXP+08.w="$NEW_DC" 2>/dev/null || true
      fi
    fi
    # 4. Static 2 MiB HugePages (skip at boot/perf-max by default so idle RAM isn't hoarded;
    #    each launch script dynamically sets vm.nr_hugepages on `start`; pass NR_HUGEPAGES=<N> or PERF_MAX_HUGEPAGES=<N> to override)
    HP_BOOT="$PERF_MAX_HUGEPAGES"
    if [[ "$NR_HUGEPAGES_SET" == "1" && "${NR_HUGEPAGES:-}" =~ ^[0-9]+$ ]]; then
      HP_BOOT="$NR_HUGEPAGES"
    fi
    if [[ "${HP_BOOT:-0}" =~ ^[0-9]+$ && "${HP_BOOT:-0}" -gt 0 ]]; then
      if [[ -x /usr/local/sbin/strata-set-hugepages ]]; then
        $SUDO /usr/local/sbin/strata-set-hugepages "$HP_BOOT" || true
      else
        $SUDO sysctl -w vm.nr_hugepages="$HP_BOOT" >/dev/null 2>&1 || true
      fi
    fi
    $SUDO sysctl -w vm.swappiness=1 >/dev/null 2>&1 || true
    echo always | $SUDO tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null 2>&1 || true
    echo advise | $SUDO tee /sys/kernel/mm/transparent_hugepage/shmem_enabled >/dev/null 2>&1 || true
    # 5. Apply MI50 runtime pp_table profile (ultra=1850/1175MHz 275W 1050mV; balanced=1800/1150MHz; stock=factory)
    PPT_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/mi50-pptable.py"
    [[ -f "$PPT_SCRIPT" ]] || PPT_SCRIPT="$WORK_ROOT/Strata/deploy/mi50/mi50-pptable.py"
    if [[ -f "$PPT_SCRIPT" ]] && [[ "$(cat /sys/module/amdgpu/parameters/ppfeaturemask 2>/dev/null || true)" == "0xffffffff" ]]; then
      $SUDO python3 "$PPT_SCRIPT" --profile "$MI50_OC_PROFILE" --backup "$WORK_ROOT/mi50_stock_pp_table.bin" || true
    fi
    # 6. Lock manual DPM: FCLK=1278MHz (+18.3%), SOCCLK=971MHz, MCLK=max, SCLK=max
    echo manual | $SUDO tee /sys/class/drm/card0/device/power_dpm_force_performance_level >/dev/null
    echo 2 | $SUDO tee /sys/class/drm/card0/device/pp_dpm_mclk >/dev/null
    echo 7 | $SUDO tee /sys/class/drm/card0/device/pp_dpm_fclk >/dev/null
    echo 7 | $SUDO tee /sys/class/drm/card0/device/pp_dpm_socclk >/dev/null
    echo 8 | $SUDO tee /sys/class/drm/card0/device/pp_dpm_sclk >/dev/null
    echo "MI50 perf-max applied: profile=$MI50_OC_PROFILE, sclk=$(tail -n 1 /sys/class/drm/card0/device/pp_dpm_sclk | awk '{print $2}'), mclk=$(grep '\*' /sys/class/drm/card0/device/pp_dpm_mclk | awk '{print $2}'), fclk=$(grep '\*' /sys/class/drm/card0/device/pp_dpm_fclk | awk '{print $2}'), hugepages=$(awk '/HugePages_Total/{print $2}' /proc/meminfo), IRQ=${IRQ:-n/a}->$AMDGPU_IRQ_CPUS, ASPM=off, MRRS=4096, CPU=performance."
    ;;
  build)
    ensure_container
    docker exec "$CTR_NAME" cmake --build /work/Strata/build-714 --target strata -j"$(nproc)"
    ;;
  start)
    ensure_container
    stop_srv
    HP_WANT="${NR_HUGEPAGES:-24200}"
    [[ "$HP_WANT" == "auto" ]] && HP_WANT=24200
    if [[ "$HP_WANT" != "keep" && -n "$HP_WANT" && "$HP_WANT" =~ ^[0-9]+$ ]]; then
      HP_CUR="$(awk '/^HugePages_Total:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)"
      if [[ "$HP_CUR" != "$HP_WANT" ]]; then
        HP_HELPER="/usr/local/sbin/strata-set-hugepages"
        if [[ $EUID -eq 0 ]]; then
          if [[ -x "$HP_HELPER" ]]; then
            "$HP_HELPER" "$HP_WANT" || true
          else
            sysctl -w "vm.nr_hugepages=$HP_WANT" >/dev/null 2>&1 || true
          fi
        elif [[ -x "$HP_HELPER" ]]; then
          if ! sudo -n "$HP_HELPER" "$HP_WANT"; then
            echo "Note: skipped vm.nr_hugepages=$HP_WANT (current=$HP_CUR; configure NOPASSWD sudo for $HP_HELPER)" >&2
          fi
        elif sudo -n sysctl -w "vm.nr_hugepages=$HP_WANT" >/dev/null 2>&1; then
          :
        else
          echo "Note: skipped vm.nr_hugepages=$HP_WANT (current=$HP_CUR; install $HP_HELPER with NOPASSWD sudo to auto-adjust)" >&2
        fi
      fi
    fi
    write_cfg
    UID_GID="$(id -u):$(id -g)"
    DOCKER_CMD=(docker exec -u "$UID_GID" -e HOME=/tmp -e PYTHONPATH=/work/Strata/terminal -e STRATA_EXACT_REPLY_CACHE="$EXACT_REPLY_CACHE" -w /work/Strata "$CTR_NAME"
      /work/Strata/.venv-714/bin/python -m serve.server --engine strata --config "$CFG_CTR" --host "$HOST" --port "$PORT")
    if [[ "$DETACH" == "1" ]]; then
      nohup "${DOCKER_CMD[@]}" >"$SRV_LOG" 2>&1 </dev/null &
      echo "Started Strata in background (log: $SRV_LOG, engine: $ENG_LOG_HOST)"
      for _ in $(seq 1 240); do
        if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
          echo "Ready! http://$HOST:$PORT/health"
          exit 0
        fi
        sleep 1
      done
      echo "Timed out waiting for /health; inspect $SRV_LOG" >&2
      exit 1
    else
      exec "${DOCKER_CMD[@]}"
    fi
    ;;
esac
