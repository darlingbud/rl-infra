# SuperMimic / reference PPO source migration

Selected code and tests are adapted from HoloMotion revision
`f52dd81ae935a828b0296f5ee0f833beb7378bf0`.
HoloMotion's project license is Apache-2.0; see LICENSE.HoloMotion.
Existing per-file notices are retained.

The source-reference tensor kernels include work adapted by HoloMotion from
zita-ch/supermimic_vibed revision
`a1508d42c9d1699a52e8233ab16d08c488441ab9`,
copyright (c) 2026 ETH Zurich, Chong Zhang, distributed under MIT;
see LICENSE.vibed and the retained upstream.json.
That implementation is an unofficial reproduction, not an official release of
the paper's code. Migration does not establish reproduction of paper results.

This repository relocates the shared task/observation/reward/normalizer/network
code into rl_infra modules; adds structured Hydra configuration, constructor
options and CPU tests; and retains the reference update equations. The original
large HoloMotion HDF5 training loader is replaced by a standalone full-clip
adapter, checked against the original reader. The G1 model builder and Warp
backend are migrated; the local lifecycle is validated with synthetic GPU
smoke tests. A separate Go2/Isaac Lab adapter adds dimension-derived single-frame
networks, exact reference-residual target conditioning and explicitly supervised
physical sensor outputs; it does not claim source G1 or paper-result parity.
Go2 bounded lifecycle acceptance is distinct from convergence/DR/deployment.
No robot meshes, datasets or checkpoints are redistributed here.
Their licenses and data permissions must be checked separately before use.

See migration.json for original source file fingerprints and target mappings.
See docs/learning/supermimic-implementation.md for the current capability gates.
