#!/usr/bin/env bash
# Usage: ./scripts/tensorboard.sh <服务器> [TASK_ID[/ATTEMPT_ID]]
# 服务器取值来自 configs/infrastructure/servers.yaml（1|2|3，别名 server3 / sever3 等亦可）。
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if ! info="$(bash "$script_dir/servers.sh" --shell "${1:-}")"; then
    echo "Usage: $0 $(bash "$script_dir/servers.sh" --usage) [TASK_ID[/ATTEMPT_ID]]" >&2
    exit 2
fi
# 提供 server=（ssh 别名）、user=、remote_root=、local_port=、remote_python=
eval "$info"

# 新任务由 worker 写入 jobs/<task_id>/<attempt_id>/runs/。
# 不修改共享 runs_root，避免影响旧训练下载和 latest_run 工具。
logdir="/home/${user}/.local/share/rl-infra/training-console/worker/jobs"
jobs_root="$logdir"
mapping_code="$(< "$script_dir/tensorboard_runs.py")"
# 可选参数是 jobs 下的相对目录；不再使用旧 runs/*/<name> 规则。
run_name="${2:-}"
if [ -n "$run_name" ]; then
    case "/$run_name/" in
        //*|*/../*|*/./*|*/.*) echo "Task path must be relative and contain no dot entries." >&2; exit 2 ;;
    esac
    logdir="${logdir}/${run_name}"
fi

command -v curl >/dev/null || { echo 'curl is required.' >&2; exit 1; }
ssh_options=(-o ConnectTimeout=10 -o ConnectionAttempts=2 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
retry_ssh() {
    local attempt
    for attempt in 1 2 3; do
        if ssh "${ssh_options[@]}" "$@"; then return 0; fi
        echo "SSH attempt ${attempt}/3 failed for ${server}." >&2
        if [ "$attempt" -lt 3 ]; then sleep 1; fi
    done
    return 1
}
echo "Preparing TensorBoard: http://127.0.0.1:${local_port}"
echo "Remote logs: ${logdir}"
# Pass the remote program as an argument: stdin heredocs are consumed on retry.
remote_script=$(cat <<'REMOTE'
set -euo pipefail
port_open() { (: < /dev/tcp/127.0.0.1/6006) 2>/dev/null; }
healthy() { curl --noproxy '*' --fail --silent --max-time 3 http://127.0.0.1:6006/data/environment >/dev/null; }
test -d "$1" || { echo "Log directory missing: $1" >&2; exit 1; }
test -x "$2" || { echo "Python executable missing: $2" >&2; exit 1; }
# helper 通过 SSH 参数传递，不要求服务器仓库已同步本机脚本。
named_logdir=$("$2" -c "$4" "$1" "$5")
echo "Named log view: $named_logdir"
if port_open; then
    healthy || { echo 'Remote 6006 is occupied but HTTP health check failed.' >&2; exit 1; }
    # 只复用相同目录，或迁移本仓库旧 runs 实例；不停止其他项目的进程。
    "$2" - "$named_logdir" "$2" "$3" "$5" <<'PY'
import os, signal, socket, sys, time
from pathlib import Path
requested, executable, legacy, jobs = sys.argv[1:]
def option(args, key):
    for i, value in enumerate(args):
        if value == key and i + 1 < len(args): return args[i + 1]
        if value.startswith(key + '='): return value.split('=', 1)[1]
    return None
for proc in Path('/proc').glob('[0-9]*'):
    try:
        if proc.stat().st_uid != os.getuid(): continue
        raw = (proc / 'cmdline').read_bytes()
        args = raw.decode().rstrip('\0').split('\0')
        if args[:3] != [executable, '-m', 'tensorboard.main']: continue
        if option(args, '--port') != '6006': continue
        if option(args, '--host') != '127.0.0.1': continue
        current = option(args, '--logdir')
        if current == requested:
            print('Reusing TensorBoard for ' + requested)
            sys.exit(0)
        views = str(Path(jobs).parent / 'tensorboard-runs')
        managed = current and (current == jobs or current.startswith(jobs + '/')
                               or current.startswith(views + '/'))
        if current != legacy and not managed:
            continue
        # 再检查命令行，避免读取进程信息后 PID 已被复用。
        if (proc / 'cmdline').read_bytes() != raw: continue
        os.kill(int(proc.name), signal.SIGTERM)
        for _ in range(50):
            if not (proc / 'cmdline').exists() or not (proc / 'cmdline').read_bytes(): break
            time.sleep(0.1)
        else: raise SystemExit('Old TensorBoard did not exit; no force kill performed.')
        for _ in range(50):
            try:
                with socket.create_connection(('127.0.0.1', 6006), timeout=0.2): pass
            except OSError:
                break
            time.sleep(0.1)
        else: raise SystemExit('Port 6006 is still occupied after legacy TensorBoard exit.')
        print('Stopped managed TensorBoard; switching to named worker job logs.')
        sys.exit(0)
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        continue
raise SystemExit('Port 6006 belongs to a different instance; refusing to stop it. '
                 'Stop that TensorBoard explicitly before retrying.')
PY
    if port_open; then
        # 相同目录时复用；旧实例退出后端口应释放。
        healthy || { echo 'Remote TensorBoard is shutting down; retry shortly.' >&2; exit 1; }
        exit 0
    fi
fi
nohup "$2" -m tensorboard.main \
    --logdir "$named_logdir" --host 127.0.0.1 --port 6006 \
    > /tmp/rl-infra-tensorboard-6006.log 2>&1 < /dev/null &
for attempt in {1..20}; do
    if healthy; then echo "TensorBoard started in background."; exit 0; fi
    sleep 0.5
done
echo "TensorBoard did not start; inspect /tmp/rl-infra-tensorboard-6006.log on the server." >&2
exit 1
REMOTE
)
if ! retry_ssh "$server" "bash -c $(printf '%q' "$remote_script") -- $(printf '%q' "$logdir") $(printf '%q' "$remote_python") $(printf '%q' "${remote_root}/runs") $(printf '%q' "$mapping_code") $(printf '%q' "$jobs_root")"; then
    echo 'Remote TensorBoard startup failed; no local forwarding was started.' >&2
    exit 1
fi

local_port_open() { (: < "/dev/tcp/127.0.0.1/${local_port}") 2>/dev/null; }
if local_port_open; then
    echo "Local port ${local_port} exists; checking HTTP connectivity."
elif retry_ssh -fN -o ExitOnForwardFailure=yes \
    -L "127.0.0.1:${local_port}:127.0.0.1:6006" "$server"; then
    echo "SSH forwarding started in background."
elif local_port_open; then
    echo "Local port ${local_port} is now listening; keeping the existing listener."
else
    echo "SSH forwarding failed." >&2
    exit 1
fi
for attempt in {1..10}; do
    if curl --noproxy '*' --fail --silent --max-time 3 \
        "http://127.0.0.1:${local_port}/data/environment" >/dev/null; then
        echo "Open http://127.0.0.1:${local_port} (this terminal can be closed)."
        echo 'If your browser uses a proxy, bypass 127.0.0.1 and localhost.'
        exit 0
    fi
    sleep 0.5
done
echo "Forwarding HTTP check failed on ${local_port}; an existing listener may be stale. No unrelated process was stopped." >&2
exit 1
