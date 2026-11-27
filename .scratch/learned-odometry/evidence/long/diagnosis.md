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
