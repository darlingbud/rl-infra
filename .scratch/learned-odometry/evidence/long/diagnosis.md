# Ballet checkpoint250 diagnosis — direct cause established, learning root cause unresolved

Server3 code HEAD verified fbd7dabef6079294f26135729d75d17464f8c6ef; clean tracked files, existing untracked long-evaluate.py preserved. Local HEAD initially285b9a2, clean. No training launched, no server code edited. Runtime instrumentation existed only in stdin Python process.

## Reproduction

Executed existing remote long-evaluate.py via stdin, changing range(510) to range(16), unique run name, output to assertion `assert not any(any(r['terminated']) for r in rows)`. Same original checkpoint and trajectory, frozen deterministic actor, full predicted schedule, frame0 reset, original termination. Output: steps0–13 false, step14 true, step15 reset; exit1 `RED: final checkpoint terminates within 16 steps`. Repeated 32-step run terminates at steps14 and29. Startup plus rollout takes seconds with cached Warp kernels. 128 identical worlds retained; reduction to one world not attempted because recipe batch contract requires128.

## Ranked hypotheses before probes

1. Learned control fails: reference target should delay failure.
2. Predicted odometry causes failure: truth input should prevent it.
3. Physics/reset/reference contract: reference target and zero control may also fail similarly.
4. Training exposure/schedule insufficient: inspect actual clocks; elapsed time alone cannot decide.

## Controlled results

| Intervention | First episode length | Trigger/value |
|---|---:|---|
| Checkpoint actor, predicted inputs |15|foot_position,0.0840545m|
| Same actor, truth input schedule |15|foot_position,0.0817716m|
| Zero residual action |17|foot_position,0.0856683m|
| Direct next-reference joint PD target |17|foot_position,0.0856683m|

Threshold0.08m, base-local foot metric. All other failure masks false: base contact, height, horizontal, orientation, orientation tracking, speed, nonfinite. At original termination height error0.0231982m, horizontal0.039768m, orientation error0.116472rad. Thus height/tilt-only interpretation would miss actual failure. At direct-reference failure joint maximum tracking error0.332892rad. Direct target and zero residual are numerically equivalent, consistent with reference-residual action baseline; no evidence of action-baseline mapping mismatch from this differential.

The causal path demonstrated is physical foot tracking error exceeding the unchanged task guard, not odometry estimation error or clip-end. Truth input does not rescue it; odometry is not necessary for this failure. Learned control fails two steps earlier than reference-only PD. Neither reference PD failure nor low training exposure alone proves a code bug or unavoidable trajectory failure: a learned residual may compensate physical lag. Underlying reason the learned residual does not compensate remains unresolved. No fix or regression-green claim.

## Exposure

Final checkpoint250:4000 vector steps,512000 transitions,3969 world updates,3953 actor and critic updates; ~284 transitions/s over1800s. Warmup32 and world-only16 complete. Truth1000+ramp10000 means only30% ramp at step4000, full predicted begins11000. Evaluation deliberately uses full predicted, but truth differential also fails. One model/policy update per vector step, imagination horizon8 and batch128 configured. These counts do not establish undertraining as the cause; comparison to original upstream training scale remains pending.

## Replay and remaining acceptance

`debug/probe.py` is a clearly marked diagnostic harness, executed on server by SSH stdin from repository root with existing Python, PYTHONPATH=. and documented MuJoCo LD_LIBRARY_PATH. Set PROBE_MODE=truth,zero,reference; choose fresh run-name suffix on rerun. It reads the pre-existing remote long-evaluate.py. Captured logs included. Earlier failed probe attempted nonexistent backend.mdp; corrected to shared_task.evaluate. A transient SSH disconnect interrupted first truth attempt; successful repeat captured here. No persistent debug instrumentation or termination relaxation.

Remaining: establish initialization error numerically, trajectory/physics timing and PD lag dynamics, compare upstream training/data/schedule contract and checkpoint progression, then determine code defect versus learning failure. Complete442-frame traversal and paired odometry accuracy remain unaccepted. This evidence is an interim diagnosis, not a completed root-cause resolution.

## Causal continuation (2026-11-27)

Ranked predictions before probes: (1) geometric/reference mismatch survives exact state replay; (2) gravity-loaded dynamic tracking changes with gravity alone; (3) action contract mismatch survives direct-reference differential; (4) learning compensation remains after preceding mechanisms are isolated.

Executed `debug/causal.py` via SSH stdin from `/home/xiaoyang/work/rl-infra-ballet-long`, using the Python/LD_LIBRARY_PATH in report.md, with `CAUSAL_MODE=kinematic`, `baseline`, and `gravity0`. Each run loads the original checkpoint through the original evaluator. Baseline and gravity0 use zero residual, 128 worlds, frame0, 20 real physical control transitions. Kinematic mode separately resets to each authored frame0–20 and evaluates FK without stepping; this is diagnostic state replay, never acceptance. Gravity0 changes only model gravity; original termination remains enabled. Full logs preserve joint errors, actuator forces, base poses and feet at each interval. No server source edits.

Measured: exact-state replay maximum foot error 8.1617e-8 m over21 frames; baseline fails transition17 at0.085668206m, reproducing prior0.085668273m within float precision. Gravity0 transition17 error0.019077444m, maximum over20 transitions0.032287259m, no termination. Therefore reference/asset static FK, foot frame and joint ordering do not explain this interval. Gravity-loaded dynamics causally accounts for a large part of deviation with reference-only control; policy and odometry are unnecessary for this mechanism. This does NOT prove reference dynamic infeasibility or a controller bug. Gravity0 is diagnostic only, not a threshold change or successful task acceptance.

Remaining precise limitation: no inverse-dynamics/contact-feasibility calculation, source/converter velocity audit, saturation-contract validation or canonical CPU dynamic differential yet. Consequently cannot honestly choose between insufficient load compensation, velocity/timing contract defect and infeasible contact/reference accelerations. Practical next discriminating experiment: replay identical q/qdot and PD targets on canonical CPU model, record contact forces and torque limits, then compare required inverse-dynamics generalized force with realizable contact/actuator forces. No fix or regression test is justified yet. Original loop remains red; diagnosis is improved but requested complete causal closure remains unfinished.

## Control contract continuation

Tagged CONTRACT-AUDIT stdin probes on server3, same frozen checkpoint/motion and 128 worlds, 20 transitions, no source changes or training. `contract_probe.py` baseline reproduces transition17 foot error0.085668236. CPU model actuator gain kp=[20,20,40] repeated, affine bias=[0,-kp,-kd] with kd=[1,1,2], gear1, force ranges ±[23.5,23.5,45]. Thus target is position with zero desired velocity; reference qvel is not an actuator input. CPU forward snapshots are included, but they are post-integration recomputations and must not be mistaken for synchronized Warp applied-force validation.

Single-variable `velocity_probe.py` adds kd*qdot_ref/kp to target (algebraically desired-velocity PD, original force limits retained); first failure transition16,0.085586488m. Missing desired velocity alone is not a rescue. `gravitycomp_probe.py` adds current-pose CPU zero-velocity joint gravity bias/kp to target, retaining limits; first failure transition16,0.087382294m. This compensates actuated joint gravity only, not unactuated base gravity/contact support; failure does not prove motion infeasibility. Baseline model snapshots report four contacts early in the interval. CPU force snapshots and base trajectories are preserved for further quantitative support analysis.

These probes do not establish causal closure: synchronized actual saturation, contact support inverse dynamics, source/generated velocity differential and canonical dynamic replay remain outstanding. No production fix or green acceptance claimed. Initial probe had wrong error key; corrected before measured baseline. First velocity attempt had float64 target; corrected to float32 before measured result. Failed run directories left as diagnostic artifacts; no active jobs remain.
