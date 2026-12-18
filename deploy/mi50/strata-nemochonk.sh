#!/usr/bin/env bash
# =============================================================================
#  strata-nemochonk.sh — AMD Instinct MI50 (gfx906) NemoChonk-Nano-95B-A7B
#  Standalone C++/HIP Engine + Mistral 5 Tekken v15 OpenAI/Anthropic Server
#
#  Architecture: 95.2B total / 6.7B active, 40 blocks (72 Megatron sublayers),
#    3-stream Wide Residual, 32x 3-step Householder GDP, 8x NoPE DSA Sparse MQA
#    (16:1, topk=2048), 4x ClampedReLU2 Dense FFN, 28x Shortcut Latent MoE
#    (512-choose-10 MXFP4, ~21.5 GiB HBM2 + 44.6 GiB DDR4 18T AVX2 hybrid),
#    built-in 1-layer depth=3 MTP (mtp_layers.0).
#
#  Usage:
#    ./strata-nemochonk.sh --preset prod -d        # Production 0.0.0.0:8082 (1M streaming KV, 64K resident, --spec 3, conf=0.25, mlock experts, 32G/64-slot RAM + 150G SSD, Plan A pack)
#    ./strata-nemochonk.sh --preset mtp -d         # 64K all-VRAM FP16 KV + --spec 3 MTP
#    ./strata-nemochonk.sh --preset solo -d        # 64K all-VRAM FP16 KV, pure T=1 (--spec 0)
#    ./strata-nemochonk.sh --preset 256k -d        # 256K streaming FP16 KV (64K resident) + --spec 3
#    ./strata-nemochonk.sh --preset 512k -d        # 512K streaming FP16 KV (64K resident) + --spec 3
#    ./strata-nemochonk.sh --preset 1m -d          # 1,048,576 (1M) max context streaming FP16 KV (64K resident) + --spec 3
#    ./strata-nemochonk.sh stop | restart | status | logs [server|engine] | build | pack | bench
#
#  Flags (also overridable via env vars):
#    -H, --host <addr>                 Bind address (HOST, prod default 0.0.0.0, others 127.0.0.1)
#    -p, --port <port>                 HTTP port (PORT, default 8082)
#    -d, --daemon                      Start in background and wait for /health
#    --preset <name>                   prod | mtp | solo | 256k | 512k | 1m (PRESET, default mtp)
#    --spec <0..3>                     MTP speculative draft depth (SPEC, 0=off, 1..3=MTP)
#    --draft-conf <float>              MTP draft confidence threshold (DRAFT_CONF, default 0.0)
#    --block-verify <0|1>              Lossless Block Verification for non-greedy sampling (BLOCK_VERIFY, default 1)
#    --reasoning-effort <low|high|max> Default Mistral 5 reasoning effort (REASONING_EFFORT, default high)
#    --ctx <N>                         Max context length (CTX)
#    --kv-resident <N>                 VRAM resident FP16 KV window (KV_RESIDENT, 0=all VRAM)
#    --chunk <N>                       Prefill chunk size (CHUNK, default 512)
#    --vram-experts-gib <F>            Override VRAM expert cache GiB (VRAM_EXPERTS_GIB, 0=auto)
#    --vram-reserve-mib <N>            Free HBM2 reserve MiB (VRAM_RESERVE_MIB, default 1024)
#    --pool-workers <N>                Xeon AVX2 CPU expert worker threads (POOL_WORKERS, default 18)
#    --mlock-experts <0|1>             mlock2(MLOCK_ONFAULT) for 44.6 GiB host expert pool (MLOCK_EXPERTS, prod default 1, others 0)
#    --expert-profile <path>           Hot expert frequency profile file (EXPERT_PROFILE)
#    --pack-dir, --pack <dir>          Pack directory inside container (PACK_DIR)
#    --nr-hugepages <auto|keep|N>      2 MiB static hugepages adjustment (NR_HUGEPAGES, default auto)
#    --api-key <key>                   Optional Bearer / x-api-key (API_KEY)
#
#  Isolated benchmark overrides (never touch production SSD cache):
#    CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0 ./strata-nemochonk.sh --preset mtp -p 8089 -d
# =============================================================================
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-$HOME/mi50-rocm}"
CTR_NAME="${CTR_NAME:-strata714}"
REPO_CTR="${REPO_CTR:-/work/Strata-nemochonk}"
BUILD_DIR="${BUILD_DIR:-$REPO_CTR/build-nemochonk-mi50}"
ENGINE_BIN="${ENGINE_BIN:-$BUILD_DIR/strata-nemochonk}"
VENV_PY="${VENV_PY:-/work/Strata/.venv-714/bin/python}"
MODEL_SRC_CTR="${MODEL_SRC_CTR:-/work/models/NemoChonk-Nano-95B-A7B-Preview}"
PACK_DIR_SET=0; [[ -n "${PACK_DIR:-}" ]] && PACK_DIR_SET=1
PACK_DIR="${PACK_DIR:-/work/Strata-data/packs/nemochonk-nano-95b}"
MODEL_NAME="${MODEL_NAME:-nemochonk-nano-95b}"

PRESET="${PRESET:-mtp}"
HOST_SET=0; [[ -n "${HOST:-}" ]] && HOST_SET=1
PORT_SET=0; [[ -n "${PORT:-}" ]] && PORT_SET=1
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8082}"
API_KEY="${API_KEY:-}"
DAEMON=0
ACTION="start"
LOG_KIND="server"
BENCH_ARGS=()

SPEC_SET=0; [[ -n "${SPEC:-}" ]] && SPEC_SET=1
DRAFT_CONF_SET=0; [[ -n "${DRAFT_CONF:-}" ]] && DRAFT_CONF_SET=1
BLOCK_VERIFY_SET=0; [[ -n "${BLOCK_VERIFY:-}" ]] && BLOCK_VERIFY_SET=1
REASONING_EFFORT_SET=0; [[ -n "${REASONING_EFFORT:-}" ]] && REASONING_EFFORT_SET=1
CTX_SET=0; [[ -n "${CTX:-}" ]] && CTX_SET=1
KV_RESIDENT_SET=0; [[ -n "${KV_RESIDENT:-}" ]] && KV_RESIDENT_SET=1
CHUNK_SET=0; [[ -n "${CHUNK:-}" ]] && CHUNK_SET=1
CONV_CACHE_MIB_SET=0; [[ -n "${CONV_CACHE_MIB:-}" ]] && CONV_CACHE_MIB_SET=1
CONV_CACHE_SLOTS_SET=0; [[ -n "${CONV_CACHE_SLOTS:-}" ]] && CONV_CACHE_SLOTS_SET=1
CONV_SPILL_MIB_SET=0; [[ -n "${CONV_SPILL_MIB:-}" ]] && CONV_SPILL_MIB_SET=1
CONV_SPILL_PERSIST_SET=0; [[ -n "${CONV_SPILL_PERSIST:-}" ]] && CONV_SPILL_PERSIST_SET=1
CONV_SPILL_DIR_SET=0; [[ -n "${CONV_SPILL_DIR:-}" ]] && CONV_SPILL_DIR_SET=1
CONV_CACHE_MIN_TOKENS_SET=0; [[ -n "${CONV_CACHE_MIN_TOKENS:-}" ]] && CONV_CACHE_MIN_TOKENS_SET=1
MLOCK_EXPERTS_SET=0; [[ -n "${MLOCK_EXPERTS:-}" ]] && MLOCK_EXPERTS_SET=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    start|stop|status|build|pack) ACTION="$1"; shift ;;
    restart) ACTION="start"; DAEMON=1; shift ;;
    logs)
      ACTION="logs"; shift
      if [[ $# -gt 0 && "$1" != -* ]]; then LOG_KIND="$1"; shift; fi ;;
    bench)
      ACTION="bench"; shift
      BENCH_ARGS=("$@"); break ;;
    --preset) PRESET="$2"; shift 2 ;;
    --preset=*) PRESET="${1#*=}"; shift ;;
    -H|--host) HOST="$2"; HOST_SET=1; shift 2 ;;
    --host=*) HOST="${1#*=}"; HOST_SET=1; shift ;;
    -p|--port) PORT="$2"; PORT_SET=1; shift 2 ;;
    --port=*) PORT="${1#*=}"; PORT_SET=1; shift ;;
    -d|--daemon) DAEMON=1; shift ;;
    --spec) SPEC="$2"; SPEC_SET=1; shift 2 ;;
    --spec=*) SPEC="${1#*=}"; SPEC_SET=1; shift ;;
    --draft-conf) DRAFT_CONF="$2"; DRAFT_CONF_SET=1; shift 2 ;;
    --draft-conf=*) DRAFT_CONF="${1#*=}"; DRAFT_CONF_SET=1; shift ;;
    --block-verify) BLOCK_VERIFY="$2"; BLOCK_VERIFY_SET=1; shift 2 ;;
    --block-verify=*) BLOCK_VERIFY="${1#*=}"; BLOCK_VERIFY_SET=1; shift ;;
    --reasoning-effort) REASONING_EFFORT="$2"; REASONING_EFFORT_SET=1; shift 2 ;;
    --reasoning-effort=*) REASONING_EFFORT="${1#*=}"; REASONING_EFFORT_SET=1; shift ;;
    --ctx|--max-ctx) CTX="$2"; CTX_SET=1; shift 2 ;;
    --ctx=*|--max-ctx=*) CTX="${1#*=}"; CTX_SET=1; shift ;;
    --kv-resident) KV_RESIDENT="$2"; KV_RESIDENT_SET=1; shift 2 ;;
    --kv-resident=*) KV_RESIDENT="${1#*=}"; KV_RESIDENT_SET=1; shift ;;
    --chunk) CHUNK="$2"; CHUNK_SET=1; shift 2 ;;
    --chunk=*) CHUNK="${1#*=}"; CHUNK_SET=1; shift ;;
    --vram-experts-gib) VRAM_EXPERTS_GIB="$2"; shift 2 ;;
    --vram-experts-gib=*) VRAM_EXPERTS_GIB="${1#*=}"; shift ;;
    --vram-reserve-mib) VRAM_RESERVE_MIB="$2"; shift 2 ;;
    --vram-reserve-mib=*) VRAM_RESERVE_MIB="${1#*=}"; shift ;;
    --pool-workers) POOL_WORKERS="$2"; shift 2 ;;
    --pool-workers=*) POOL_WORKERS="${1#*=}"; shift ;;
    --mlock-experts) MLOCK_EXPERTS="$2"; MLOCK_EXPERTS_SET=1; shift 2 ;;
    --mlock-experts=*) MLOCK_EXPERTS="${1#*=}"; MLOCK_EXPERTS_SET=1; shift ;;
    --expert-profile) EXPERT_PROFILE="$2"; shift 2 ;;
    --expert-profile=*) EXPERT_PROFILE="${1#*=}"; shift ;;
    --pack-dir|--pack) PACK_DIR="$2"; PACK_DIR_SET=1; shift 2 ;;
    --pack-dir=*|--pack=*) PACK_DIR="${1#*=}"; PACK_DIR_SET=1; shift ;;
    --nr-hugepages) NR_HUGEPAGES="$2"; shift 2 ;;
    --nr-hugepages=*) NR_HUGEPAGES="${1#*=}"; shift ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --api-key=*) API_KEY="${1#*=}"; shift ;;
    -h|--help)
      awk 'NR>1{print} NR>5 && /^# ===/{exit}' "$0"
      exit 0 ;;
    *)
      echo "Unknown argument: $1 (use -h/--help for usage)" >&2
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
  echo "Error: Docker container '$CTR_NAME' does not exist." >&2
  exit 1
}

if [[ "$ACTION" == "start" || "$ACTION" == "build" || "$ACTION" == "pack" || "$ACTION" == "bench" ]]; then
  ensure_container
fi

# Preset defaults
case "$PRESET" in
  prod)
    [[ "$HOST_SET" == "0" ]] && HOST="0.0.0.0"
    [[ "$PORT_SET" == "0" ]] && PORT="8082"
    [[ "$CTX_SET" == "0" ]] && CTX=1048576
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=65536
    [[ "$SPEC_SET" == "0" ]] && SPEC=3
    [[ "$DRAFT_CONF_SET" == "0" ]] && DRAFT_CONF="0.25"
    [[ "$CONV_CACHE_MIB_SET" == "0" ]] && CONV_CACHE_MIB=32768
    [[ "$CONV_CACHE_SLOTS_SET" == "0" ]] && CONV_CACHE_SLOTS=64
    [[ "$CONV_SPILL_MIB_SET" == "0" ]] && CONV_SPILL_MIB=153600
    [[ "$CONV_SPILL_PERSIST_SET" == "0" ]] && CONV_SPILL_PERSIST=1
    [[ "$CONV_CACHE_MIN_TOKENS_SET" == "0" ]] && CONV_CACHE_MIN_TOKENS=512
    [[ "$MLOCK_EXPERTS_SET" == "0" ]] && MLOCK_EXPERTS=1
    if [[ "$PACK_DIR_SET" == "0" ]] && docker exec "$CTR_NAME" test -r "/work/Strata-data/packs/nemochonk-nano-95b-plana/trunk.bin" 2>/dev/null; then
      PACK_DIR="/work/Strata-data/packs/nemochonk-nano-95b-plana"
    fi
    ;;
  mtp|default)
    [[ "$CTX_SET" == "0" ]] && CTX=65536
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=0
    [[ "$SPEC_SET" == "0" ]] && SPEC=3
    [[ "$DRAFT_CONF_SET" == "0" ]] && DRAFT_CONF="0.0"
    ;;
  solo)
    [[ "$CTX_SET" == "0" ]] && CTX=65536
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=0
    [[ "$SPEC_SET" == "0" ]] && SPEC=0
    [[ "$DRAFT_CONF_SET" == "0" ]] && DRAFT_CONF="0.0"
    ;;
  256k)
    [[ "$CTX_SET" == "0" ]] && CTX=262144
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=65536
    [[ "$SPEC_SET" == "0" ]] && SPEC=3
    [[ "$DRAFT_CONF_SET" == "0" ]] && DRAFT_CONF="0.0"
    ;;
  512k)
    [[ "$CTX_SET" == "0" ]] && CTX=524288
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=65536
    [[ "$SPEC_SET" == "0" ]] && SPEC=3
    [[ "$DRAFT_CONF_SET" == "0" ]] && DRAFT_CONF="0.0"
    ;;
  1m|1024k)
    [[ "$CTX_SET" == "0" ]] && CTX=1048576
    [[ "$KV_RESIDENT_SET" == "0" ]] && KV_RESIDENT=65536
    [[ "$SPEC_SET" == "0" ]] && SPEC=3
    [[ "$DRAFT_CONF_SET" == "0" ]] && DRAFT_CONF="0.0"
    ;;
  *)
    echo "Unknown --preset '$PRESET' (valid: prod, mtp, solo, 256k, 512k, 1m)" >&2
    exit 1 ;;
esac

# Validate & apply remaining defaults
SPEC="${SPEC:-3}"
DRAFT_CONF="${DRAFT_CONF:-0.0}"
BLOCK_VERIFY="${BLOCK_VERIFY:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
case "$REASONING_EFFORT" in
  low|high|max) ;;
  *)
    echo "Unknown --reasoning-effort '$REASONING_EFFORT' (valid: low, high, max)" >&2
    exit 1 ;;
esac

CHUNK="${CHUNK:-512}"
VRAM_EXPERTS_GIB="${VRAM_EXPERTS_GIB:-0}"
VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-1024}"
POOL_WORKERS="${POOL_WORKERS:-18}"
MLOCK_EXPERTS="${MLOCK_EXPERTS:-0}"
EXPERT_PROFILE="${EXPERT_PROFILE:-/work/run/nemochonk-expert-profile.bin}"
NR_HUGEPAGES="${NR_HUGEPAGES:-auto}"

CONV_CACHE_MIB="${CONV_CACHE_MIB:-8192}"
CONV_CACHE_SLOTS="${CONV_CACHE_SLOTS:-16}"
CONV_SPILL_MIB="${CONV_SPILL_MIB:-0}"
CONV_SPILL_PERSIST="${CONV_SPILL_PERSIST:-0}"
CONV_SPILL_DIR="${CONV_SPILL_DIR:-/work/Strata-data/conversation-spill-pool/nemochonk-nano-mxfp4}"
CONV_CACHE_MIN_TOKENS="${CONV_CACHE_MIN_TOKENS:-512}"
EXACT_REPLY_CACHE="${EXACT_REPLY_CACHE:-1}"
DEFAULT_TEMP="${DEFAULT_TEMP:-}"
ENGINE_READY_S="${ENGINE_READY_S:-900}"

RUN_HOST="$WORK_ROOT/run"
if [[ "$PORT" == "8082" ]]; then
  RUN_PREFIX="nemochonk"
else
  RUN_PREFIX="nemochonk-${PORT}"
fi
CFG_HOST="$RUN_HOST/${RUN_PREFIX}.cfg.json"
CFG_CTR="/work/run/${RUN_PREFIX}.cfg.json"
SRV_PID_HOST="$RUN_HOST/${RUN_PREFIX}-server.pid"
ENG_PID_HOST="$RUN_HOST/${RUN_PREFIX}-engine.pid"
SRV_LOG_HOST="$RUN_HOST/${RUN_PREFIX}-server.log"
ENG_LOG_HOST="$RUN_HOST/${RUN_PREFIX}-engine.log"
ENG_LOG_CTR="/work/run/${RUN_PREFIX}-engine.log"

case "$HOST" in
  0.0.0.0|"::"|"[::]") PROBE_HOST="127.0.0.1" ;;
  *) PROBE_HOST="$HOST" ;;
esac

SRV_PAT="[n]emochonk_serve\.py.*--port[[:space:]]+${PORT}([[:space:]]|\$)"
ENG_PAT="${BUILD_DIR}/[s]trata-nemochonk[^[:space:]]*[[:space:]]+--serve"
ALL_NC_SRV_PAT="[n]emochonk_serve\.py"
ALL_NC_ENG_PAT="build-nemochonk-mi50/[s]trata-nemochonk[^[:space:]]*[[:space:]]+--serve"

stop_nemochonk() {
  local mode="${1:-self}"
  local sp="$SRV_PAT" ep="$ENG_PAT"
  if [[ "$mode" == "all" ]]; then
    sp="$ALL_NC_SRV_PAT"
    ep="$ALL_NC_ENG_PAT"
  fi
  for pf in "$SRV_PID_HOST" "$ENG_PID_HOST"; do
    if [[ -f "$pf" ]]; then
      local pid
      pid="$(cat "$pf" 2>/dev/null || true)"
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
      fi
    fi
  done
  docker exec "$CTR_NAME" pkill -TERM -f "$sp" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! docker exec "$CTR_NAME" pgrep -f "($sp|$ep)" >/dev/null 2>&1; then
      rm -f "$SRV_PID_HOST" "$ENG_PID_HOST"
      return 0
    fi
    sleep 0.5
  done
  docker exec "$CTR_NAME" pkill -TERM -f "$ep" 2>/dev/null || true
  for _ in $(seq 1 10); do
    if ! docker exec "$CTR_NAME" pgrep -f "($sp|$ep)" >/dev/null 2>&1; then
      rm -f "$SRV_PID_HOST" "$ENG_PID_HOST"
      return 0
    fi
    sleep 0.5
  done
  docker exec "$CTR_NAME" pkill -KILL -f "$sp" 2>/dev/null || true
  docker exec "$CTR_NAME" pkill -KILL -f "$ep" 2>/dev/null || true
  rm -f "$SRV_PID_HOST" "$ENG_PID_HOST"
  sleep 1
}

check_port_free() {
  # Fail cleanly if another non-NemoChonk service (e.g. Qwen4 on :8082) owns the port.
  if ss -H -tln "sport = :${PORT}" 2>/dev/null | grep -q LISTEN; then
    echo "Error: TCP port ${PORT} is already in use on this host:" >&2
    ss -tlnp "sport = :${PORT}" 2>/dev/null || true
    if [[ "$PORT" == "8082" ]]; then
      echo "Hint: if Qwen4-35B-A3B is running on :8082, stop it cleanly first with:" >&2
      echo "  $WORK_ROOT/Strata-mi50-q4/deploy/mi50/strata-qwen4-35b.sh stop" >&2
    fi
    exit 1
  fi
}

apply_hugepages() {
  local want="$NR_HUGEPAGES"
  if [[ "$want" == "keep" || -z "$want" ]]; then
    return 0
  fi
  if [[ "$want" == "auto" ]]; then
    # NemoChonk's 44.6 GiB host expert pool (experts.bin) is mmap'd with MADV_HUGEPAGE (THP).
    # Static 2 MiB hugetlbfs reservations would reduce RAM available to file-backed mmap/THP,
    # so auto clears leftover static hugepages to 0 unless the caller explicitly requests <N>.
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
    sudo -n "$helper" "$want" || echo "Note: skipped vm.nr_hugepages=$want (current=$cur)" >&2
  elif sudo -n sysctl -w "vm.nr_hugepages=$want" >/dev/null 2>&1; then
    :
  else
    echo "Note: skipped vm.nr_hugepages=$want (current=$cur)" >&2
  fi
}

case "$ACTION" in
  stop)
    stop_nemochonk self
    echo "Stopped NemoChonk-Nano-95B server (port=${PORT})."
    exit 0 ;;
  status)
    echo "=== NemoChonk-95B Processes (port=${PORT}) ==="
    docker exec "$CTR_NAME" pgrep -af "($ALL_NC_SRV_PAT|$ALL_NC_ENG_PAT)" || echo "Not running."
    echo "=== HTTP /health (http://${PROBE_HOST}:${PORT}/health) ==="
    curl -fsS "http://${PROBE_HOST}:${PORT}/health" 2>/dev/null | python3 -m json.tool 2>/dev/null || echo "Unreachable."
    echo "=== Host Memory & HugePages ==="
    awk '/^(MemTotal|MemAvailable|HugePages_Total|HugePages_Free|AnonHugePages):/' /proc/meminfo 2>/dev/null || true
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
      cmake -S $REPO_CTR/engine/src/nemochonk -B $BUILD_DIR -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_HIP_ARCHITECTURES=gfx906
      cmake --build $BUILD_DIR --target strata-nemochonk -j16
    "
    echo "Built $BUILD_DIR/strata-nemochonk (gfx906)."
    exit 0 ;;
  pack)
    docker exec "$CTR_NAME" bash -lc "
      set -e
      $VENV_PY $REPO_CTR/terminal/tools/nemochonk_pack.py \
        --model-dir $MODEL_SRC_CTR \
        --out-dir $PACK_DIR
    "
    echo "Packed NemoChonk-Nano-95B into $PACK_DIR."
    exit 0 ;;
  bench)
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    BENCH_PY="$SCRIPT_DIR/bench-nemochonk.py"
    if [[ ! -f "$BENCH_PY" ]]; then
      BENCH_PY="$WORK_ROOT/Strata-nemochonk/deploy/mi50/bench-nemochonk.py"
    fi
    exec python3 "$BENCH_PY" "${BENCH_ARGS[@]}"
    ;;
esac

# Pre-flight checks
for _req in "$ENGINE_BIN" "$PACK_DIR/trunk.bin" "$PACK_DIR/experts.bin" "$PACK_DIR/tekken.json"; do
  if ! docker exec "$CTR_NAME" test -r "$_req" 2>/dev/null; then
    echo "Error: required artifact missing/unreadable in $CTR_NAME: $_req" >&2
    exit 1
  fi
done
if [[ "$SPEC" -gt 0 ]] && ! docker exec "$CTR_NAME" test -r "$PACK_DIR/mtp.bin" 2>/dev/null; then
  echo "Warning: $PACK_DIR/mtp.bin not found; falling back to --spec 0" >&2
  SPEC=0
fi

# Stop any prior NemoChonk server on our GPU, verify port is free, configure hugepages
stop_nemochonk all
check_port_free
apply_hugepages

mkdir -p "$RUN_HOST"
if [[ "$CONV_SPILL_MIB" != "0" && "$CONV_SPILL_PERSIST" == "1" ]]; then
  docker exec -u "$(id -u):$(id -g)" "$CTR_NAME" mkdir -p "$CONV_SPILL_DIR"
fi

# Generate JSON server config cleanly
python3 - << PY
import json

args = [
    "--pack", "$PACK_DIR",
    "--ctx", "$CTX",
    "--kv-resident", "$KV_RESIDENT",
    "--chunk", "$CHUNK",
    "--spec", "$SPEC",
    "--draft-conf", "$DRAFT_CONF",
    "--block-verify", "$BLOCK_VERIFY",
    "--vram-reserve-mib", "$VRAM_RESERVE_MIB",
    "--pool-workers", "$POOL_WORKERS",
    "--mlock-experts", "$MLOCK_EXPERTS",
    "--conversation-cache-mib", "$CONV_CACHE_MIB",
    "--conversation-cache-slots", "$CONV_CACHE_SLOTS",
    "--conversation-cache-min-tokens", "$CONV_CACHE_MIN_TOKENS",
    "--conversation-spill-mib", "$CONV_SPILL_MIB",
]
if "$VRAM_EXPERTS_GIB" not in ("", "0", "0.0"):
    args += ["--vram-experts-gib", "$VRAM_EXPERTS_GIB"]
if "$EXPERT_PROFILE":
    args += ["--expert-profile", "$EXPERT_PROFILE"]
if "$CONV_SPILL_MIB" not in ("", "0"):
    if "$CONV_SPILL_DIR":
        args += ["--conversation-spill-dir", "$CONV_SPILL_DIR"]
    if "$CONV_SPILL_PERSIST" == "1":
        args += ["--conversation-spill-persist"]

env = {
    "ROCM_PATH": "/opt/rocm",
    "HIP_VISIBLE_DEVICES": "${HIP_VISIBLE_DEVICES:-0}",
}
for _k, _v in [
    ("STRATA_VERIFY_PROFILE", "${STRATA_VERIFY_PROFILE:-}"),
    ("STRATA_NC_PROFILE", "${STRATA_NC_PROFILE:-}"),
    ("STRATA_NC_MOE_U8_ACT", "${STRATA_NC_MOE_U8_ACT:-}"),
    ("STRATA_NC_FFN_U8_ACT", "${STRATA_NC_FFN_U8_ACT:-}"),
    ("STRATA_NC_DSA_KV_BF16", "${STRATA_NC_DSA_KV_BF16:-}"),
    ("STRATA_NC_PROMOTE_PER_STEP", "${STRATA_NC_PROMOTE_PER_STEP:-}"),
]:
    if _v != "":
        env[_k] = _v

cfg = {
    "exe": "$ENGINE_BIN",
    "args": args,
    "cwd": "$REPO_CTR",
    "pack_dir": "$PACK_DIR",
    "tekken": "$PACK_DIR/tekken.json",
    "model_name": "$MODEL_NAME",
    "arch": "nemochonk95b",
    "reasoning_effort": "$REASONING_EFFORT",
    "log": "$ENG_LOG_CTR",
    "host": "$HOST",
    "port": int("$PORT"),
    "engine_ready_s": float("$ENGINE_READY_S"),
    "sampling": {
        "temperature": float("$DEFAULT_TEMP") if ("$DEFAULT_TEMP" and "$DEFAULT_TEMP" != "none") else 1.0,
        "top_p": 1.0,
        "min_p": 0.005,
    },
    "env": env,
}
with open("$CFG_HOST", "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PY

SRV_CMD=(
  docker exec -u "$(id -u):$(id -g)" -e HOME=/tmp
  -e "STRATA_EXACT_REPLY_CACHE=${EXACT_REPLY_CACHE}"
  -w "$REPO_CTR" "$CTR_NAME"
  "$VENV_PY" "${REPO_CTR}/terminal/serve/nemochonk_serve.py"
  --config "$CFG_CTR"
  --host "$HOST" --port "$PORT"
)
if [[ -n "$API_KEY" ]]; then
  SRV_CMD+=(--api-key "$API_KEY")
fi

echo "Starting NemoChonk-Nano-95B [preset=$PRESET ctx=$CTX kv_res=$KV_RESIDENT spec=$SPEC draft_conf=$DRAFT_CONF bv=$BLOCK_VERIFY effort=$REASONING_EFFORT workers=$POOL_WORKERS vram_res=${VRAM_RESERVE_MIB}MiB conv_ram=${CONV_CACHE_MIB}MiB spill=${CONV_SPILL_MIB}MiB(persist=$CONV_SPILL_PERSIST)] on http://${HOST}:${PORT}"

if [[ "$DAEMON" == "1" ]]; then
  nohup "${SRV_CMD[@]}" > "$SRV_LOG_HOST" 2>&1 < /dev/null &
  SRV_WRAP_PID=$!
  echo "$SRV_WRAP_PID" > "$SRV_PID_HOST"
  for _ in $(seq 1 300); do
    if ! kill -0 "$SRV_WRAP_PID" 2>/dev/null; then
      echo "Server process exited early; tailing logs:" >&2
      tail -n 40 "$SRV_LOG_HOST" >&2 || true
      tail -n 40 "$ENG_LOG_HOST" >&2 || true
      exit 1
    fi
    if curl -fsS "http://${PROBE_HOST}:${PORT}/health" >/dev/null 2>&1; then
      # Record container engine PID for clean inspection
      docker exec "$CTR_NAME" pgrep -f "$ENG_PAT" | head -n 1 > "$ENG_PID_HOST" 2>/dev/null || true
      echo "Ready on http://${HOST}:${PORT} (logs: $SRV_LOG_HOST / $ENG_LOG_HOST)"
      exit 0
    fi
    sleep 1
  done
  echo "Timed out waiting for /health; tailing logs:" >&2
  tail -n 40 "$SRV_LOG_HOST" >&2 || true
  tail -n 40 "$ENG_LOG_HOST" >&2 || true
  exit 1
else
  exec "${SRV_CMD[@]}"
fi
