# Mimic / SuperMimic public task refactor

Baseline: `aae3db4`, branch `supermimic`. Untracked `assets/motions/panda_walk_20261103/` is unrelated and must remain untouched.

Status legend: `[ ]` pending, `[-]` in progress, `[x]` implemented and locally verified. Physical acceptance is recorded separately; moving configuration files alone does not complete an item.

- [-] Public versioned tracking errors, masks and aggregation; retain legacy metric meaning.
- [ ] Public trajectory coordinates, sampling, interpolation, clip boundaries and reset transforms.
- [ ] Symmetric standing/reference residual actions, clipping, previous-action and calibration contracts.
- [ ] Public termination with one authoritative threshold source; failure/timeout/clip-end behavior.
- [ ] Independent standard-to-engine qpos/qvel/actuator maps; permutation acceptance tests.
- [ ] Initialization/randomization definitions and backend capability checks.
- [ ] Public evaluation protocol, model/algorithm separation and normalization lifecycle.
- [ ] Hydra directory/schema/CLI/platform migration and explicit legacy compatibility.
- [ ] Checkpoint/export configuration and state compatibility contracts.
- [ ] CPU regression and applicable physical sampling/update/evaluation/save/resume/export smoke.
- [ ] Documentation, supported/validated matrix, staged commits and lease-protected pushes.

## Evidence and limitations

- Baseline local status checked: only unrelated panda data is untracked; no repository AGENTS.md found.
- Baseline reward already shares `control_transition_v1` input semantics. IsaacLab physical comparison is not accepted yet.
- No new long training is authorized. Remote smoke must use an isolated source directory and preserve running sources/logs/models.

## Stage 1 — public transition semantics

Implemented public `physical_tracking_v1` errors with explicit mean-of-per-state-RMSE, terminal-inclusive valid masks and versioned logging in IsaacLab and Warp. Historical unversioned keys retain their definitions. Sampling/clock/interpolation moved from observation into `environment/motion/sampling.py`; multi-clip integer offsets use the same boundary primitive. Added explicit trajectory coordinates/layout identity. Residual target construction is shared, and IsaacLab reference tasks now actually honor the standing baseline selection. Height/tilt and differentiable termination moved into the task layer. `termination.height_error_m` / `tilt_error` are the authoritative parameters of control_transition_v1, with reward fields retained as checked aliases. Added PPO Go2 Warp recipe, removing the artificial Go2-algorithm coupling in validation.

Independent named MuJoCo maps are used by Warp reads, resets and target writes. A real MuJoCo test reorders the body tree and actuators independently and matches canonical PD states/forces to 1e-12; duplicate/missing/incompatible drives fail.

Validation so far: config/tracking/learning + anchor regression 292 passed / 28 skipped; subsequent trajectory metadata/source fixture tests 36 passed; Go2 data/gradient/public semantic checks 11 passed. These are CPU acceptance, not IsaacLab physical parity. The source-only anchor test fixture lacked the baseline transition_reward flag; its fixture now declares the actual contract explicitly.

Remote observations: origin/supermimic is still aae3db41b95ec3c38710c54899bdf475189b02ea. server2 has an AMP long task in its original directory; server3 currently has no matching training process and 15 MiB GPU usage. Neither running source nor prior artifacts were modified.
