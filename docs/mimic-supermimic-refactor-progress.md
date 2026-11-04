# Mimic / SuperMimic public task refactor

Baseline: `aae3db4`, branch `supermimic`. Untracked `assets/motions/panda_walk_20261103/` is unrelated and must remain untouched.

Status legend: `[ ]` pending, `[-]` in progress, `[x]` implemented and locally verified. Physical acceptance is recorded separately; moving configuration files alone does not complete an item.

- [x] Public versioned tracking errors, masks and aggregation; retain legacy metric meaning.
- [x] Public trajectory coordinates, sampling, interpolation, clip boundaries and reset transforms.
- [x] Symmetric standing/reference residual actions, clipping, previous-action and calibration contracts.
- [x] Public termination with one authoritative threshold source; failure/timeout/clip-end behavior.
- [x] Independent standard-to-engine qpos/qvel/actuator maps; permutation acceptance tests.
- [x] Initialization/randomization definitions and backend capability checks.
- [x] Public evaluation protocol, model/algorithm separation and normalization lifecycle.
- [x] Hydra directory/schema/CLI/platform migration and explicit legacy compatibility.
- [x] Checkpoint/export configuration and state compatibility contracts.
- [-] CPU regression and applicable physical sampling/update/evaluation/save/resume/export smoke.
- [-] Documentation, supported/validated matrix, staged commits and lease-protected pushes.

## Evidence and limitations

- Baseline local status checked: only unrelated panda data is untracked; no repository AGENTS.md found.
- Baseline reward already shares `control_transition_v1` input semantics. IsaacLab physical comparison is not accepted yet.
- No new long training is authorized. Remote smoke must use an isolated source directory and preserve running sources/logs/models.

## Stage 1 — public transition semantics

Implemented public `physical_tracking_v1` errors with explicit mean-of-per-state-RMSE, terminal-inclusive valid masks and versioned logging in IsaacLab and Warp. Historical unversioned keys retain their definitions. Sampling/clock/interpolation moved from observation into `environment/motion/sampling.py`; multi-clip integer offsets use the same boundary primitive. Added explicit trajectory coordinates/layout identity. Residual target construction is shared, and IsaacLab reference tasks now actually honor the standing baseline selection. Height/tilt and differentiable termination moved into the task layer. `termination.height_error_m` / `tilt_error` are the authoritative parameters of control_transition_v1, with reward fields retained as checked aliases. Added PPO Go2 Warp recipe, removing the artificial Go2-algorithm coupling in validation.

Independent named MuJoCo maps are used by Warp reads, resets and target writes. A real MuJoCo test reorders the body tree and actuators independently and matches canonical PD states/forces to 1e-12; duplicate/missing/incompatible drives fail.

Validation so far: config/tracking/learning + anchor regression 292 passed / 28 skipped; subsequent trajectory metadata/source fixture tests 36 passed; Go2 data/gradient/public semantic checks 11 passed. These are CPU acceptance, not IsaacLab physical parity. The source-only anchor test fixture lacked the baseline transition_reward flag; its fixture now declares the actual contract explicitly.

Remote observations: origin/supermimic is still aae3db41b95ec3c38710c54899bdf475189b02ea. server2 has an AMP long task in its original directory; server3 currently has no matching training process and 15 MiB GPU usage. Neither running source nor prior artifacts were modified.

## Stage 2 — configuration ownership and integration

- Canonical Hydra groups moved into robot/sim/task/model/algorithm/run. Legacy files forward, CLI aliases warn, and unknown fields remain strict.
- MuJoCo/PhysX asset and passive-parameter ownership is under sim robot groups. Composed legacy robot fields remain checked aliases for existing consumers.
- Added explicit standard joint order and standing pose. Named motion adaptation canonicalizes columns; missing/duplicate names fail. Continuous concatenated-clip sampling and rank-safe reset transforms are public and tested.
- Added public task/tracking protocol selection, null native failure guards in public recipes, and common termination in the CPU evaluator. The native Go2 shared learner now uses control_transition_v1 on actual pre/post transition inputs when selected, rather than silently keeping native torque/acceleration semantics.
- Reference actor/critic/world-model construction moved into model/network. Algorithm source schedules and normalization lifecycle remain distinct.
- Source initialization/DR constants moved into strict task recipes with explicit strategies, distributions, triggers and validation; source values audited against HoloMotion f52dd81.
- Standard-foot-link geometry is selected explicitly by new public comparison recipes; old native-contact geometry remains available. All54 standard FK checks use direct source body positions without offsets or relaxed tolerance.
- Checkpoint/export contracts include actual resolved configuration, coordinate/keypoint/action/tracking semantics and relevant new source hashes. Recovery rejects contract changes and restarts physics episodes explicitly.

Validation at the stage-2 snapshot: full local suite **380 passed, 28 skipped**, 11 subtests; four expected legacy-override migration warnings. Canonical Go2 Warp PPO/SuperMimic shared configurations compare equal. Five historical source recipe expansions compare equal for every pre-existing field against aae3db4 (Mimic, AMP yaw, AMP multi-turn, G1 HoloMotion, old Go2 Warp).

An isolated source archive is running short server3 Warp validation in `/home/xiaoyang/work/rl-infra-public-task-20261104-stage2`. Assets are linked read-only by usage from the prior isolated reward directory; no old source/config/log/model is written. Final results are pending and must not be represented as accepted yet.

## Stage 3 — integration findings and corrections

Stage-2 physical acceptance produced real evidence rather than just preflight: server3 Warp SuperMimic completed 14 initial vector steps (4 world / 2 actor / 4 critic optimizer steps), then episode-boundary recovery reached 24 total vector steps (8 world / 6 actor / 12 critic). Both runs completed all54 full-clip evaluation and TorchScript export. Capacity-overflow worlds were zero; ordinary solver-limit status bits were observed and remain reported.

The first intentionally small smoke failed because its algorithm-update budget covered only world events; it correctly emitted training_error.json without a success marker. The corrected budget preserved schedule semantics.

Stage-3 IsaacLab physical smoke completed PPO reference and SuperMimic standing paths, each 8 initial vector steps plus 4 after independent-process recovery, checkpointing and actor export. Independent full 10-second stand-clip evaluation completed in each case. These tests do not establish cross-engine physics equivalence.

The new Go2 Warp PPO smoke exposed remaining G1 constants in the PPO constructor (73 goal width and 29 action standard deviations). These have been replaced by the task's declared goal/critic/joint dimensions. A real Go2 rollout/update test checks network dimensions and changed policy weights; source G1 initialization parity is retained. The failed smoke is retained for diagnosis and is not counted as acceptance.

Additional implementation checks: zero-error tracking gradients are finite; native scalar/dynamics construction moved to model/network; public native PPO has no model/replay algorithm configuration (historical comparison recipe remains explicit); G1 nominal controls and MuJoCo passive parameters are now authored in their proper groups; native checkpoint payloads include actual config/policy/state semantics; portable NumPy observers honor executed-action history through squash/clipping instead of recording an incompatible raw output.

Final implementation CPU acceptance: **386 passed, 28 skipped**, 11 subtests, four expected compatibility warnings. The final no-fallback asset-construction guard also passed the focused route/G1-initialization suite (33 passed). Final-source Warp PPO physical revalidation is still required after the dimension fix.

The public native world model's residual feature now also uses the executed residual, so saturated raw actions do not describe different physical controls. A metamorphic test verifies raw 100 and boundary 20 give identical dynamics inputs in the public contract; historical raw-action recipes retain their input behavior. Final full CPU suite after this change: **387 passed, 28 skipped**, 11 subtests, four expected migration warnings.

## CPU evaluation closure

The existing CPU/ONNX evaluator previously read native contact centres even for a public foot-link task. Public recipes now pass the declared robot points into the MuJoCo address adapter, leaving collision geoms and inertials unchanged. The CPU evaluator uses the same continuous sampler, physical_tracking_v1 errors and reductions, retains the terminal transition and masks continued viewing after first failure. Legacy backend_native viewing keeps its historical contact-point measurements. A real MuJoCo FK test directly matches Board foot origins and separately demonstrates the original 2 mm point separation; a terminal/tail test exercises the CPU metrics adapter.

Standard Go2 keypoints are authored once and shared by native and reference robot recipes. Their physical interface is validated. G1 metadata explicitly identifies tracked link origins rather than incorrectly calling them Go2 contact centres. The public policy coordinate contract records the actual point definitions. The initializer also rejects nonfinite adaptive-return temperatures before simulation.

Full CPU suite including this closure: **390 passed, 28 skipped**, 11 subtests, four expected migration warnings. Original RSL compatibility-loop/CPU ONNX end-to-end smoke is pending below; no physical success is claimed from just these unit checks.

CPU execution now has an actual strict `sim/mujoco/cpu.yaml` profile consumed by sim2sim, with engine/executor, asset and timestep recorded separately from the frozen training Sim configuration. Unknown profile fields and engine substitutions fail; selecting the evaluation-only CPU profile for batched training gives an explicit capability error. Full CPU suite: **395 passed, 28 skipped**, 11 subtests.

The original RSL Mimic PPO entry (in a fresh 5fc6211 directory with the pinned vendored fork copied unchanged) completed 2 iterations, restored in a fresh process for one further iteration, and produced validated TorchScript and ONNX exports. A direct CPU full-clip run of that actual export is the remaining acceptance step.
