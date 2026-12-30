#!/usr/bin/env bash
# =============================================================================
#  dev-mi50.sh — Mac <-> MI50 (192.168.98.111) 一键工程化开发/验收/发布脚本
#
#  设计目标（防呆、可复现、绝不污染线上 22.8 GiB SSD 对话缓存）：
#    1. 全部走免密 SSH (ubuntu@192.168.98.111 / ssh alias `mi50`)，不含任何密码
#    2. 编译后自动跑 ELF 0-spill 门禁，寄存器溢出立刻亮红灯拦截
#    3. 压测强制隔离在 :8089 + CONV_SPILL_MIB=0，且通过 trap 保证无论成功/报错/Ctrl-C
#       都会自动用 `--preset q5-prod -d` 恢复线上 :8082 服务
#    4. 支持 `snapshot` 留底稳定二进制 (`strata.last_good`) 与 `rollback` 秒级回滚
#
#  常用子命令:
#    ./deploy/mi50/dev-mi50.sh status              # 查看线上 :8082 健康、显存、SSD 缓存接管状态
#    ./deploy/mi50/dev-mi50.sh sync                # 仅同步本地改动到 MI50 服务器
#    ./deploy/mi50/dev-mi50.sh snapshot            # 把当前线上验证通过的 strata 备份为 strata.last_good
#    ./deploy/mi50/dev-mi50.sh build               # 同步 -> 容器内编译 strata -> 自动跑 ELF 0-spill 门禁
#    ./deploy/mi50/dev-mi50.sh audit [-v]          # 仅跑 ELF 0-spill 寄存器门禁（不影响线上 :8082）
#    ./deploy/mi50/dev-mi50.sh parity              # 编译并运行 mmvq_multi_parity & native_grouped_parity（自动停/复 :8082）
#    ./deploy/mi50/dev-mi50.sh bench [short24|long8|suite7|all]
#                                                  # 在 :8089 与 strata.last_good 做隔离配对 A/B，完后自动恢复 :8082
#    ./deploy/mi50/dev-mi50.sh deploy              # 同步部署脚本并以 --preset q5-prod -d 重启验证 :8082
#    ./deploy/mi50/dev-mi50.sh rollback            # 秒级回滚到 strata.last_good 并重启验证 :8082
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_LOCAL="$(cd "$SCRIPT_DIR/../.." && pwd)"

MI50_HOST="${MI50_HOST:-ubuntu@192.168.98.111}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/ubuntu/mi50-rocm}"
REMOTE_REPO="${REMOTE_REPO:-$REMOTE_ROOT/Strata-mi50-q4}"
REMOTE_BUILD="${REMOTE_BUILD:-$REMOTE_REPO/build-q4lite-mi50}"
CTR_NAME="${CTR_NAME:-strata714}"
CTR_REPO="/work/Strata-mi50-q4"
CTR_BUILD="$CTR_REPO/build-q4lite-mi50"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)

info() { printf "\033[1;36m[mi50]\033[0m %s\n" "$*"; }
ok()   { printf "\033[1;32m[ OK ]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[WARN]\033[0m %s\n" "$*" >&2; }
err()  { printf "\033[1;31m[FAIL]\033[0m %s\n" "$*" >&2; }

rssh() {
  ssh "${SSH_OPTS[@]}" "$MI50_HOST" "$@"
}

check_ssh() {
  if ! rssh "true" >/dev/null 2>&1; then
    err "Passwordless SSH to $MI50_HOST failed. Verify ~/.ssh/config & authorized_keys."
    exit 1
  fi
}

cmd_sync() {
  info "Syncing local repo (engine/deploy/terminal/tools/docs) -> $MI50_HOST:$REMOTE_REPO ..."
  rsync -azrR \
    --exclude='.DS_Store' \
    --exclude='__pycache__/' \
    --exclude='terminal/.venv*' \
    --exclude='build*/' \
    -e "ssh ${SSH_OPTS[*]}" \
    --files-from=<(printf '%s\n' engine deploy terminal tools docs/MI50_QWEN4_35B.md AGENTS.md .gitignore) \
    "$REPO_LOCAL/" "$MI50_HOST:$REMOTE_REPO/"
  ok "Sync complete (local HEAD: $(git -C "$REPO_LOCAL" rev-parse --short HEAD))."
}

cmd_snapshot() {
  local rev
  rev="$(git -C "$REPO_LOCAL" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  info "Saving remote $REMOTE_BUILD/strata -> strata.last_good (rev=$rev) ..."
  rssh "
    set -e
    test -x '$REMOTE_BUILD/strata'
    cp -f '$REMOTE_BUILD/strata' '$REMOTE_BUILD/strata.last_good'
    echo '$rev $(date -Iseconds)' > '$REMOTE_BUILD/strata.last_good.rev'
    ls -lh '$REMOTE_BUILD/strata' '$REMOTE_BUILD/strata.last_good'
  "
  ok "Snapshot saved as strata.last_good."
}

cmd_audit() {
  local flag="${1:-}"
  info "Running gfx906 ELF 0-spill quality gate (read-only, :8082 unaffected) ..."
  rssh "docker exec '$CTR_NAME' python3 '$CTR_REPO/deploy/mi50/elf-audit-gfx906.py' '$CTR_BUILD' $flag"
}

cmd_build() {
  local build_tests=0
  if [[ "${1:-}" == "--with-tests" ]]; then
    build_tests=1
  fi
  cmd_sync
  if [[ "$build_tests" == "1" ]]; then
    info "Building strata + parity tests inside $CTR_NAME ..."
    rssh "docker exec '$CTR_NAME' ninja -C '$CTR_BUILD' strata mmvq_multi_parity native_grouped_parity"
  else
    info "Building strata inside $CTR_NAME ..."
    rssh "docker exec '$CTR_NAME' ninja -C '$CTR_BUILD' strata"
  fi
  ok "Build succeeded."
  cmd_audit
}

restore_prod_remote() {
  local preset="${PRESET:-q5-prod}"
  local extra_env=""
  if [[ -n "${MODEL:-}" ]]; then
    extra_env+="MODEL=$(printf '%q' "$MODEL") "
  fi
  if [[ -n "${PLE_MODE:-}" ]]; then
    extra_env+="PLE_MODE=$(printf '%q' "$PLE_MODE") "
  fi
  info "Restoring production :8082 (--preset $preset -d${MODEL:+, MODEL=$MODEL}${PLE_MODE:+, PLE_MODE=$PLE_MODE}) ..."
  rssh "
    set -e
    '$REMOTE_REPO/deploy/mi50/strata-qwen4-35b.sh' stop -p 8089 >/dev/null 2>&1 || true
    ${extra_env}'$REMOTE_REPO/deploy/mi50/strata-qwen4-35b.sh' --preset '$preset' -d
    curl -fsS http://127.0.0.1:8082/health; echo ''
    tail -n 60 '$REMOTE_ROOT/run/qwen4-35b-prod-engine.log' | grep -E 'engine started:|STRATA_NATIVE_DENSE_ARENA|64-row SoA|Split-Nibble|PLE table locked|KV streaming:|conversation cache: SSD tier|adopted|VRAM free' | tail -n 10 || true
  "
  ok "Production :8082 restored and healthy."
}

cmd_status() {
  rssh "
    echo '=== 1. /health (:8082) ==='
    curl -fsS http://127.0.0.1:8082/health && echo '' || echo 'DOWN / UNREACHABLE'
    echo ''
    echo '=== 2. Binaries & Last-Good Snapshot ==='
    ls -lh '$REMOTE_BUILD/strata' '$REMOTE_BUILD/strata.last_good' 2>/dev/null || true
    test -f '$REMOTE_BUILD/strata.last_good.rev' && echo -n 'last_good rev: ' && cat '$REMOTE_BUILD/strata.last_good.rev' || true
    echo ''
    echo '=== 3. Latest Startup & SSD Cache Adoption ==='
    grep -E 'engine started:|64-row SoA|Split-Nibble|conversation cache: SSD tier|conversations adopted|VRAM free with everything loaded' '$REMOTE_ROOT/run/qwen4-35b-prod-engine.log' | tail -n 6 || true
    echo ''
    echo '=== 4. MI50 GPU Status ==='
    rocm-smi 2>/dev/null || true
  "
}

cmd_parity() {
  warn "Temporarily pausing :8082 to run GPU parity tests (will auto-restore via trap)..."
  trap 'restore_prod_remote' EXIT
  cmd_sync
  rssh "
    set -e
    '$REMOTE_REPO/deploy/mi50/strata-qwen4-35b.sh' stop -p 8082 || true
    sleep 2
    docker exec '$CTR_NAME' ninja -C '$CTR_BUILD' mmvq_multi_parity native_grouped_parity
    echo '=== Running mmvq_multi_parity ==='
    docker exec '$CTR_NAME' '$CTR_BUILD/mmvq_multi_parity'
    echo '=== Running native_grouped_parity ==='
    docker exec '$CTR_NAME' '$CTR_BUILD/native_grouped_parity'
  "
  ok "All GPU parity tests PASSED."
}

cmd_bench() {
  local mode="${1:-short24}"
  case "$mode" in
    short24|long8|suite7|all) ;;
    *) err "Unknown bench mode '$mode' (valid: short24, long8, suite7, all)"; exit 2 ;;
  esac

  if ! rssh "test -x '$REMOTE_BUILD/strata.last_good'"; then
    err "No baseline binary found at $REMOTE_BUILD/strata.last_good."
    err "Run './deploy/mi50/dev-mi50.sh snapshot' on a known-good build first."
    exit 1
  fi

  warn "Pausing :8082 for isolated :8089 paired A/B bench (CONV_SPILL_MIB=0). Production :8082 WILL auto-restore on exit."
  trap 'restore_prod_remote' EXIT

  rssh "
    set -e
    '$REMOTE_REPO/deploy/mi50/strata-qwen4-35b.sh' stop -p 8082 || true
    sleep 2
    OUT_DIR='$REMOTE_ROOT/run/bench_auto'
    mkdir -p \"\$OUT_DIR\"

    stop_bench_arm() {
      docker exec '$CTR_NAME' pkill -TERM -f '[t]mp_auto_bench\.cfg\.json' 2>/dev/null || true
      for _ in \$(seq 1 40); do
        if ! docker exec '$CTR_NAME' pgrep -f '([t]mp_auto_bench\.cfg\.json|build-(714|q4lite-mi50)/[s]trata(\.last_good)?[[:space:]]+--serve|build-vision/bin/[s]trata-vision)' >/dev/null 2>&1; then
          return 0
        fi
        sleep 0.5
      done
      docker exec '$CTR_NAME' pkill -TERM -f '(build-(714|q4lite-mi50)/[s]trata(\.last_good)?[[:space:]]+--serve|build-vision/bin/[s]trata-vision)' 2>/dev/null || true
      for _ in \$(seq 1 10); do
        if ! docker exec '$CTR_NAME' pgrep -f '([t]mp_auto_bench\.cfg\.json|build-(714|q4lite-mi50)/[s]trata(\.last_good)?[[:space:]]+--serve|build-vision/bin/[s]trata-vision)' >/dev/null 2>&1; then
          return 0
        fi
        sleep 0.5
      done
      docker exec '$CTR_NAME' pkill -KILL -f '([t]mp_auto_bench\.cfg\.json|build-(714|q4lite-mi50)/[s]trata(\.last_good)?[[:space:]]+--serve|build-vision/bin/[s]trata-vision)' 2>/dev/null || true
      sleep 1
    }

    run_one_arm() {
      local tag=\"\$1\"
      local exe=\"\$2\"
      local script=\"\$3\"
      stop_bench_arm
      python3 - << PY
import json
cfg = json.load(open('$REMOTE_ROOT/run/qwen4-35b-prod.cfg.json'))
cfg['exe'] = '\$exe'
cfg['port'] = 8089
cfg['host'] = '127.0.0.1'
cfg['log'] = '/work/run/bench_auto/' + '\$tag' + '.engine.log'
args = cfg['args']
out = []
i = 0
while i < len(args):
    if args[i] == '--conversation-cache-mib': out += [args[i], '8192']; i += 2
    elif args[i] == '--conversation-cache-slots': out += [args[i], '8']; i += 2
    elif args[i] == '--conversation-spill-mib': out += [args[i], '0']; i += 2
    elif args[i] == '--conversation-spill-persist': i += 1
    elif args[i] == '--conversation-cache-min-free-mib': i += 2
    else: out.append(args[i]); i += 1
cfg['args'] = out
cfg.get('env', {}).pop('STRATA_SPILL_POOL_ROOT', None)
cfg.get('env', {}).pop('STRATA_SPILL_SHARED_POOL', None)
json.dump(cfg, open('$REMOTE_ROOT/run/tmp_auto_bench.cfg.json', 'w'), indent=2)
PY
      rm -f \"\$OUT_DIR/\${tag}.engine.log\" \"\$OUT_DIR/\${tag}.server.log\"
      docker exec -d -u 1000:1000 -e HOME=/tmp -e PYTHONPATH='$CTR_REPO/terminal' -w '$CTR_REPO' '$CTR_NAME' \
        bash -lc '/work/Strata/.venv-714/bin/python -m serve.server --engine strata --config /work/run/tmp_auto_bench.cfg.json --host 127.0.0.1 --port 8089 --parallel 1 > /work/run/bench_auto/'\"\$tag\"'.server.log 2>&1'
      for _ in \$(seq 1 180); do
        if curl -fsS http://127.0.0.1:8089/health >/dev/null 2>&1; then break; fi
        if ! docker exec '$CTR_NAME' pgrep -f 'tmp_auto_bench\.cfg\.json' >/dev/null 2>&1; then
          echo \"[ERR] \${tag} serve.server exited before /health became ready:\" >&2
          tail -n 40 \"\$OUT_DIR/\${tag}.server.log\" \"\$OUT_DIR/\${tag}.engine.log\" 2>/dev/null >&2 || true
          exit 1
        fi
        sleep 1
      done
      if ! curl -fsS http://127.0.0.1:8089/health >/dev/null; then
        tail -n 40 \"\$OUT_DIR/\${tag}.server.log\" \"\$OUT_DIR/\${tag}.engine.log\" 2>/dev/null >&2 || true
        exit 1
      fi
      if [[ \"\$script\" == *bench_mtp1207_vs_df2.py ]]; then
        python3 \"\$script\" --url http://127.0.0.1:8089 --tag \"\$tag\" --out \"\$OUT_DIR/\${tag}.json\"
      else
        python3 \"\$script\" --url http://127.0.0.1:8089 --tag \"\$tag\"
      fi
      stop_bench_arm
    }

    run_pair() {
      local suite=\"\$1\"
      local script=\"\$2\"
      run_one_arm \"\${suite}_base\" '$CTR_BUILD/strata.last_good' \"\$script\"
      run_one_arm \"\${suite}_new\"  '$CTR_BUILD/strata'           \"\$script\"
      python3 - << PY
import re
def parse(p):
    tok=ms=acc=att=rnd=n=0
    for l in open(p):
        m = re.search(r'strata serve: prompt \d+ tokens = .*?, (\d+) generated in (\d+) ms \([\d.]+ tok/s\), drafts accepted (\d+) of (\d+)', l)
        if m:
            g=int(m.group(1))
            if g <= 4: continue
            tok+=g; ms+=int(m.group(2)); acc+=int(m.group(3)); att+=int(m.group(4)); rnd+=(g-int(m.group(3))); n+=1
    return n, tok, ms, acc, att, rnd
a = parse('\$OUT_DIR/\${suite}_base.engine.log')
b = parse('\$OUT_DIR/\${suite}_new.engine.log')
at, bt = a[1]/(a[2]/1000.0), b[1]/(b[2]/1000.0)
am, bm = a[2]/a[5], b[2]/b[5]
print(f'\n=== PAIRED RESULT [\$suite] ({a[0]} reqs, {a[1]} tok) ===')
print(f'  last_good : {at:7.2f} tok/s | {am:6.2f} ms/rnd | acc {a[3]}/{a[4]} ({100*a[3]/max(a[4],1):.2f}%)')
print(f'  candidate : {bt:7.2f} tok/s | {bm:6.2f} ms/rnd | acc {b[3]}/{b[4]} ({100*b[3]/max(b[4],1):.2f}%)')
print(f'  delta     : {(bt/at-1)*100:+6.2f}% tok/s | {(bm/am-1)*100:+6.2f}% ms/rnd')
PY
    }

    if [[ '$mode' == 'short24' || '$mode' == 'all' ]]; then
      run_pair 'short24' '$REMOTE_ROOT/run/bench_1208/bench_16x_t1.py'
    fi
    if [[ '$mode' == 'long8' || '$mode' == 'all' ]]; then
      run_pair 'long8' '$REMOTE_ROOT/run/bench_1208/bench_long8_t1.py'
    fi
    if [[ '$mode' == 'suite7' || '$mode' == 'all' ]]; then
      run_pair 'suite7' '$REMOTE_ROOT/run/bench_mtp1207_vs_df2.py'
    fi
    rm -f '$REMOTE_ROOT/run/tmp_auto_bench.cfg.json'
  "
  ok "Paired A/B benchmark [$mode] completed."
}

cmd_deploy() {
  cmd_sync
  cmd_audit
  restore_prod_remote
}

cmd_rollback() {
  if ! rssh "test -x '$REMOTE_BUILD/strata.last_good'"; then
    err "No $REMOTE_BUILD/strata.last_good binary available for rollback."
    exit 1
  fi
  warn "Rolling back $REMOTE_BUILD/strata <- strata.last_good ..."
  rssh "cp -f '$REMOTE_BUILD/strata.last_good' '$REMOTE_BUILD/strata'"
  restore_prod_remote
  ok "Rollback complete."
}

usage() {
  awk 'NR>1{print} NR>5 && /^# ===/{exit}' "$0" | sed 's/^# \{0,2\}//'
}

ACTION="${1:-help}"
shift || true
case "$ACTION" in
  status)   check_ssh; cmd_status "$@" ;;
  sync)     check_ssh; cmd_sync "$@" ;;
  snapshot) check_ssh; cmd_snapshot "$@" ;;
  audit)    check_ssh; cmd_audit "$@" ;;
  build)    check_ssh; cmd_build "$@" ;;
  parity)   check_ssh; cmd_parity "$@" ;;
  bench)    check_ssh; cmd_bench "$@" ;;
  deploy)   check_ssh; cmd_deploy "$@" ;;
  rollback) check_ssh; cmd_rollback "$@" ;;
  -h|--help|help) usage ;;
  *) err "Unknown command: $ACTION"; usage; exit 2 ;;
esac
