# RSL-RL compatibility fork

This directory vendors `rsl-rl-lib==3.0.1`, the version required by the
current Isaac Lab integration. The maintained fork is named
`rsl_rl_ad_v1`; local version: `3.0.1+ad.v1`.

Backports are intentionally limited to runtime safety features:

- early NaN/Inf checks for observations, actions, rewards, PPO loss, gradients,
  and parameters;
- mandatory positive `log_std` parameterization;
- configurable `min_noise_std`, `max_noise_std`, and `fixed_noise_std`;
- log-standard-deviation clamping before every distribution update.
- PPO diagnostics for approximate KL, clip fraction, explained variance, and
  gradient norms before and after clipping.

Old scalar-std checkpoints are intentionally unsupported. The v5
Batch/Distribution APIs are not included because they require breaking
changes in the Isaac Lab wrapper and task configuration. Keep this fork pinned
until that integration is upgraded and tested as one unit.

Install with:

```bash
python -m pip install --no-build-isolation --no-deps -e third_party/rsl_rl
```

Verify the active interpreter before training with:

```bash
python scripts/check_rsl_rl_ad.py
```

The check must report all three of the following values and exits non-zero on
any mismatch:

```text
fork=rsl_rl_ad_v1
version=3.0.1+ad.v1
source=<repository>/third_party/rsl_rl/rsl_rl/__init__.py
```

The repository training, play, and isolated-evaluation entry points run the
same fail-fast check automatically before importing Isaac Lab's RSL-RL
integration.
