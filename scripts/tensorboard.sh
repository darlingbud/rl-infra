#!/usr/bin/env bash
# Usage: ./scripts/tensorboard.sh 1|2|9|15 (server1/server2 aliases also accepted)
set -euo pipefail

remote_python=/home/ubuntu/miniconda3/envs/env_isaaclab/bin/python
case "${1:-}" in
    1|server1|sever1)
        server=server1
        local_port=16001
        logdir=/home/xiaoyang/work/rl-infra/runs
        remote_python=/home/xiaoyang/miniconda3/envs/env_isaaclab/bin/python
        ;;
    2|server2|sever2)
        server=server2
        local_port=16002
        logdir=/home/xiaoyang/work/rl-infra/runs
        remote_python=/home/xiaoyang/miniconda3/envs/env_isaaclab/bin/python
        ;;
    9|vm-48-9|xiaoyang-server)
        server=vm-48-9
        local_port=16009
        logdir=/home/ubuntu/work/rl-infra/runs
        ;;
    15|vm-48-15)
        server=vm-48-15
        local_port=16015
        logdir=/home/ubuntu/work/rl-infra/runs
        ;;
    *) echo "Usage: $0 1|2|9|15 (or server1|server2|vm-48-9|vm-48-15)" >&2; exit 2 ;;
esac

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
    > /tmp/sim2real-tensorboard-6006.log 2>&1 < /dev/null &
for attempt in {1..20}; do
    if healthy; then echo "TensorBoard started in background."; exit 0; fi
    sleep 0.5
done
echo "TensorBoard did not start; inspect /tmp/sim2real-tensorboard-6006.log on the server." >&2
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
