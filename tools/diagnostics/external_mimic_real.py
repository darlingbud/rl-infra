"""Explicit external-package commissioning; existing MOVE/watchdog guards apply."""
import sys

import numpy as np

from external_mimic_sdk import load_runtime


def checked_runtime(path):
    c, r, policy, builder = load_runtime(path)
    # Offline real-entry smoke test, including boundary wrapping and action ABI.
    for step in (0, len(r['joint_pos'])-1, len(r['joint_pos'])):
        frame = builder.frame_index(step)
        obs = builder.build(step=step, base_quat=builder.reference_quaternion(step),
                            omega_body=np.zeros(3), q=r['joint_pos'][frame],
                            dq=r['joint_vel'][frame], raw=np.zeros(12))
        output = policy.run(None, {'observation_history': obs})[0]
        if output.shape != (1, 12) or not np.isfinite(output).all():
            raise ValueError('External policy offline inference failed')
    print('[external] CSV policy order: ' + ', '.join(c['names']))
    print('[external] Repeating reference, current-frame residual, clamped lookahead; '
          'joint order remains an accepted assumption, not upstream-verified')
    return c, r, policy, builder


if __name__ == '__main__':
    from rl_infra.cli import onnx_real
    # Override only this process's loader; reuse the audited real control sequence.
    onnx_real.load_runtime = checked_runtime
    # Conservative overspeed behavior; unfiltered actor dq matches SDK trial.
    # 站立 2 s → 保持 1 s → 进入 RL。插在最前，命令行上再给同名参数仍可覆盖（argparse 取最后一个）。
    sys.argv[1:1] = ['--joint-speed-mode', 'stop', '--velocity-filter-alpha', '1.0',
                     '--stand-time', '2', '--official-stand-hold-time', '1',
                     '--track-start-time', '0.5', '--hold-time', '0.2']
    print('[external] 启动时序：站立 2s → 等待 1s → 转参考 0.5s → 进入 RL '
          '（阻尼下放 4s 保留，可用 --prestand-damp-time 0 去掉；命令行再给同名参数可覆盖）')
    onnx_real.main()
