#!/usr/bin/env bash
# =============================================================================
#  strata-714-upstream.sh — MI50 (gfx906) 上游 Strata 0.1.70+ 调优部署脚本
#
#  用法:
#    ./strata-714-upstream.sh               # 前台启动（默认 iq3_s, 256K, KV流式32K, 127.0.0.1:8081）
#    ./strata-714-upstream.sh -d            # 后台启动并等待 /health 就绪
#    ./strata-714-upstream.sh -H 0.0.0.0 -d # 局域网监听（推荐设置 API_KEY）
#    ./strata-714-upstream.sh stop | status | logs [engine] | build | perf-max | dpm-high
#
#  常用环境变量覆盖:
#    QUANT=iq3_s  CTX=262144  KV_RESIDENT=32768  PORT=8081  HOST=127.0.0.1
#    DRAFTING=auto|dflash2|mtp (默认 auto: 优先 Strata 微调版 DFlash2 strata1 pack，其次原版 DFlash2，最后回退 MTP)
#    SPEC=8 (strata1 默认 8 -> 91.4~96.6+ tok/s; 原版 DFlash2 默认 6; MTP 默认 4)  DRAFT_CONF=0.50  SPEC_MIN_P=0.7
#    POOL_WORKERS=18  PLE_IO=ram  VRAM_RESERVE_MIB=512  CONV_CACHE_MIB=16384
#    DENSE_I8=1 (W8A8 INT8 sdot4 预填充; 设 0 回退 FP16)  GR_SPLIT=1  GR_DOWN_ROWS=1
#    BIT_EXACT=1 (一键回退 100% 比特精确 FP16 预填充 + 非拆分 HC 解码)
#    ATTN_DOT2=2 (0=FP32, 1=V_DOT2, 2=V_DOT2+推荐)  DECODE_TIMING=0  PREFILL_TIMING=0
# =============================================================================
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-$HOME/mi50-rocm}"
CTR_NAME="${CTR_NAME:-strata714}"
IMAGE="${IMAGE:-mixa3607/rocm-gfx906:7.14-complete}"
MODELS_HOST="${MODELS_HOST:-$WORK_ROOT/models}"

QUANT="${QUANT:-iq3_s}"
CTX="${CTX:-262144}"
KV_RESIDENT="${KV_RESIDENT:-32768}"
PORT="${PORT:-8081}"
HOST="${HOST:-127.0.0.1}"
API_KEY="${API_KEY:-}"
POOL_WORKERS="${POOL_WORKERS:-18}"
AUX_CPUS="${AUX_CPUS:-auto}"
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
VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-512}"
CONV_CACHE_MIB="${CONV_CACHE_MIB:-16384}"
MODEL_ID="${MODEL_ID:-qwen3.8-flash}"

BIT_EXACT="${BIT_EXACT:-0}"
ATTN_DOT2="${ATTN_DOT2:-2}"
GDN_HEAD="${GDN_HEAD:-1}"
GDN_PP="${GDN_PP:-2}"
SELECT_SIMT="${SELECT_SIMT:-2}"
HIP_SWIGLU_FUSED="${HIP_SWIGLU_FUSED:-1}"
PROMPT_F16="${PROMPT_F16:-1}"
DENSE_I8="${DENSE_I8:-1}"
DENSE_I8_ROT_BLOCK="${DENSE_I8_ROT_BLOCK:-256}"
DENSE_I8_MIN_N="${DENSE_I8_MIN_N:-512}"
DENSE_I8_SLICE_MIB="${DENSE_I8_SLICE_MIB:-64}"
DENSE_I8_SKIP_K="${DENSE_I8_SKIP_K:-}"
GR_SPLIT="${GR_SPLIT:-1}"
GR_DOWN_ROWS="${GR_DOWN_ROWS:-1}"
IQ_MT_MIN="${IQ_MT_MIN:-1}"
IQ256_GATHER="${IQ256_GATHER:-0}"
DECODE_TIMING="${DECODE_TIMING:-0}"
PREFILL_TIMING="${PREFILL_TIMING:-0}"
ROCBLAS_TABLE="${ROCBLAS_TABLE:-/work/Strata/terminal/tools/hip/gfx906-rocblas-5.5.0.cd957402309.txt}"

if [[ "$BIT_EXACT" == "1" ]]; then
  DENSE_I8=0
  GR_SPLIT=0
  GR_DOWN_ROWS=0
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
  docker exec "$CTR_NAME" pkill -f 'serve.server' >/dev/null 2>&1 || true
  docker exec "$CTR_NAME" pkill -f 'build-714/strata' >/dev/null 2>&1 || true
  sleep 1
  echo "Stopped Strata server (if running)."
}

write_cfg() {
  local gguf_dir="/models/Qwen3.8-Flash-Next-GSQ-RCO-GGUF-IQ3_S/IQ3_S"
  local s1="$gguf_dir/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
  local s2="$gguf_dir/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
  python3 - "$CFG_HOST" << PYEOF
import json, sys
cfg = {
  "exe": "/work/Strata/build-714/strata",
  "args": [
    "--pack", "/work/Strata-data/packs/${QUANT}",
    "--native", "${s1}",
    "--ple-gguf", "${s2}",
    "--expert-profile", "/work/Strata/terminal/data/expert-profile.bin",
    "--expert-cache", "auto",
    "--prefill", "auto",
    "--max-context", "${CTX}",
    "--kv", "int8",
    "--kv-resident", "${KV_RESIDENT}",
    "--pool-workers", "${POOL_WORKERS}",
    "--aux-cpus", "${AUX_CPUS}",
    "--ple-io", "${PLE_IO}",
    "--pcie-frac", "0",
    "--vram-reserve-mib", "${VRAM_RESERVE_MIB}",
    "--conversation-cache-mib", "${CONV_CACHE_MIB}",
  ],
  "cwd": "/work/Strata",
  "tokenizer": "/work/Strata-data/packs/${QUANT}/tokenizer",
  "model_name": "${MODEL_ID}",
  "log": "${ENG_LOG_CTR}",
  "host": "${HOST}",
  "port": int("${PORT}"),
  "backend": "hip",
  "env": {
    "STRATA_PREFILL_CPU_SHARE": "0",
    "STRATA_ROUTE_TAIL_SKIP": "0",
    "STRATA_ADAPT_OVERLAP": "0",
    "STRATA_NAN_GUARD": "1",
    "STRATA_SH_STREAM": "${SH_STREAM}",
    "STRATA_HIP_PROMPT_F16": "${PROMPT_F16}",
    "STRATA_GFX906_ATTN_QUERY_SWIZZLE": "1",
    "STRATA_GFX906_ATTN_REDUCE12": "1",
    "STRATA_GFX906_ATTN_DOT2": "${ATTN_DOT2}",
    "STRATA_GDN_HEAD": "${GDN_HEAD}",
    "STRATA_GDN_PP": "${GDN_PP}",
    "STRATA_SELECT_SIMT": "${SELECT_SIMT}",
    "STRATA_ROCBLAS_TUNING": "${ROCBLAS_TABLE}",
    "STRATA_HIP_SWIGLU_FUSED": "${HIP_SWIGLU_FUSED}",
    "STRATA_GR_SPLIT": "${GR_SPLIT}",
    "STRATA_GR_DOWN_ROWS": "${GR_DOWN_ROWS}",
    "STRATA_IQ_MT_MIN": "${IQ_MT_MIN}",
    "STRATA_IQ256_GATHER": "${IQ256_GATHER}",
  }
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
if "${DENSE_I8}" == "1":
  cfg["env"].update({
    "STRATA_DENSE_I8": "1",
    "STRATA_DENSE_I8_ROT": "1",
    "STRATA_DENSE_I8_QV2": "1",
    "STRATA_DENSE_I8_ROT64": "1",
    "STRATA_DENSE_I8_ROT_BLOCK": "${DENSE_I8_ROT_BLOCK}",
    "STRATA_DENSE_I8_F32O": "1",
    "STRATA_DENSE_I8_UPMIX": "1",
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
    start|stop|status|logs|build|dpm-high|perf-max) CMD="$1"; shift ;;
    -d) DETACH=1; shift ;;
    -H) HOST="$2"; shift 2 ;;
    -p) PORT="$2"; shift 2 ;;
    -q) QUANT="$2"; shift 2 ;;
    -c) CTX="$2"; shift 2 ;;
    engine) LOG_TARGET="engine"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

case "$CMD" in
  stop)
    stop_srv
    ;;
  status)
    echo -n "GPU DPM: "; cat /sys/class/drm/card0/device/power_dpm_force_performance_level 2>/dev/null || echo "n/a"
    echo -n "CPU Gov: "; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "n/a"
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
    echo high | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level >/dev/null
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
      echo performance | sudo tee "$g" >/dev/null
    done
    echo "MI50 DPM=high + all $(nproc) CPU cores forced to performance governor."
    ;;
  build)
    ensure_container
    docker exec "$CTR_NAME" cmake --build /work/Strata/build-714 --target strata -j"$(nproc)"
    ;;
  start)
    ensure_container
    stop_srv
    write_cfg
    UID_GID="$(id -u):$(id -g)"
    DOCKER_CMD=(docker exec -u "$UID_GID" -e HOME=/tmp -e PYTHONPATH=/work/Strata/terminal -w /work/Strata "$CTR_NAME"
      /work/Strata/.venv-714/bin/python -m serve.server --engine strata --config "$CFG_CTR" --host "$HOST" --port "$PORT")
    if [[ "$DETACH" == "1" ]]; then
      nohup "${DOCKER_CMD[@]}" >"$SRV_LOG" 2>&1 </dev/null &
      echo "Started Strata in background (log: $SRV_LOG, engine: $ENG_LOG_HOST)"
      for _ in $(seq 1 120); do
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
