#!/usr/bin/env bash
# Usage: ./scripts/tensorboard.sh <服务器> [RUN_NAME]
# 服务器取值来自 configs/infrastructure/servers.yaml（1|2|3，别名 server3 / sever3 等亦可）。
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if ! info="$(bash "$script_dir/servers.sh" --shell "${1:-}")"; then
    echo "Usage: $0 $(bash "$script_dir/servers.sh" --usage) [RUN_NAME]" >&2
    exit 2
fi
# 提供 server=（ssh 别名）、logdir=（远端 runs）、local_port=、remote_python=
eval "$info"

# Optional second argument limits TensorBoard to a single run instead of all of runs/.
# A bare name maps to runs/*/<name>（实验档由 config.name 决定，改名后不再是 runs/default；
# 远端 shell 会展开这个 glob）; a name containing '/' is relative to runs/.
run_name="${2:-}"
if [ -n "$run_name" ]; then
    case "$run_name" in
        /*|..|.|.*) echo "RUN_NAME must not be an absolute path or dot entry." >&2; exit 2 ;;
    esac
    case "$run_name" in
        */*) logdir="${logdir}/${run_name}" ;;
        *)   logdir="${logdir}/*/${run_name}" ;;
    esac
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
if port_open; then
    healthy || { echo 'Remote 6006 is occupied but HTTP health check failed.' >&2; exit 1; }
    echo "Remote TensorBoard responds; reusing it without changing its log directory."
    echo "If it was started for the old project, restart that TensorBoard with --logdir $1."
    exit 0
fi
test -x "$2" || { echo "Python executable missing: $2" >&2; exit 1; }
nohup "$2" -m tensorboard.main \
    --logdir "$1" --host 127.0.0.1 --port 6006 \
    > /tmp/rl-infra-tensorboard-6006.log 2>&1 < /dev/null &
for attempt in {1..20}; do
    if healthy; then echo "TensorBoard started in background."; exit 0; fi
    sleep 0.5
done
echo "TensorBoard did not start; inspect /tmp/rl-infra-tensorboard-6006.log on the server." >&2
exit 1
REMOTE
)
if ! retry_ssh "$server" "bash -c $(printf '%q' "$remote_script") -- $(printf '%q' "$logdir") $(printf '%q' "$remote_python")"; then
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
