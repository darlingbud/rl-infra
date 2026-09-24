#!/usr/bin/env bash
# 本地 → 服务器：拉取最新代码与轨迹包，然后后台拉起串行训练队列。
#
# 用法：
#   bash tools/server_management/dance30/launch.sh <1|2> [--wait-idle] [--dry-run]
#
#   1|2         目标服务器（server1 / server2）
#   --wait-idle 先等到该机上没有其它 sim2real.cli.train 进程再开始（用于让正在跑的 run 先结束）
#   --dry-run   只打印队列将要执行的命令，不真正训练
#
# 队列在服务器上以 nohup 后台运行，日志：~/work/rl-infra/log_archive/dance30_<host>.log
#
# 分支约定：`origin/test` 是唯一生产分支，服务器与本地都以它为准（同步就是 `git pull --ff-only`）。
# 它受分支保护，普通推送会被转成 Codeup 代码评审而分支不动，需要显式放行：
#   git push -o review=no origin test
set -euo pipefail

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 2
fi
case "$1" in
    1|server1) host=server1; group=server1 ;;
    2|server2) host=server2; group=server2 ;;
    *) echo "只支持 1 / 2（server1 / server2）" >&2; exit 2 ;;
esac
shift
extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --wait-idle) extra+=(--wait-idle) ;;
        --dry-run) extra+=(--dry-run) ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
    shift
done

queue_log="log_archive/dance30_${group}.log"
remote="cd \$HOME/work/rl-infra \
  && echo \"当前提交: \$(git rev-parse --short HEAD)\" \
  && git pull --ff-only \
  && echo \"轨迹包: \$(ls -d assets/motions/*/ | wc -l) 个\" \
  && test -f tools/server_management/dance30/${group}.list \
  && mkdir -p log_archive \
  && nohup env SIM2REAL_TRAIN_PYTHON=\$HOME/miniconda3/envs/env_isaaclab/bin/python \
       bash tools/server_management/dance30/run_queue.sh \
       tools/server_management/dance30/${group}.list ${extra[*]:-} \
       > ${queue_log} 2>&1 </dev/null & \
  sleep 5; echo \"队列进程: \$(pgrep -af 'run_queue.sh tools/server_management/dance30' | head -3)\""

echo "=== 在 $host 上启动队列（清单 ${group}.list）==="
echo "日志: $host:~/work/rl-infra/$queue_log"
ssh -o BatchMode=yes "$host" "$remote"
echo
echo "观察方式："
echo "  ssh $host 'tail -f ~/work/rl-infra/$queue_log'"
echo "  ./scripts/latest_run.sh $host 5"
echo "  本地拉取检查点: ./scripts/download.sh $host default <run-name> --checkpoint model_2999.pt"
