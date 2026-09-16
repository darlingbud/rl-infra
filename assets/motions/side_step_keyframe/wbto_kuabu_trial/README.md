# kuabu WBTO RK2 candidate — NOT accepted for training

Source: ../motion.npz, SHA256 98c5c666b9c0b82441c848fdeab2754438a7ce4abe4cf649ee398134017dda98.
Original is not modified. This bundle's motion.npz is also copied as
../motion_wbto_rk2_candidate.npz for same-directory comparison.

Input/output: identical 13 NPZ fields, dtypes and shapes; 141 frames, 50 Hz,
2.8 seconds. Joint and contact names/orders, timestamps and authored contacts
are unchanged. Body positions/orientations and world twists are recomputed
from optimized URDF q/v. Velocities are dynamics state velocities, not a fresh
finite difference of the 50 Hz positions; landing impulses can create jumps.

Method: ordinary m2kdr full-floating-base contact WBTO, BoxFDDP, RK2, 1500
iterations, state weight 10, fixed contact timing, URDF model matching training.
Collision sphere centers (offset -0.002,0,0; radius 0.022 m) replace the old
generic foot point. Point contact constrains the sphere center at radius above
ground; this is not a detailed rolling spherical-contact model.
Generic jumping takeoff-speed reward is disabled for this side-step motion.

Result: NOT converged. Reloaded RK2 one-step residual 0 under the same model;
torque is within 90% URDF effort limits. However max joint speed 34.06 rad/s,
contact slip 0.1498 m/s, max contact position error 6.28 mm, negative normal
force -0.436 N and friction violation 1.146 N remain. Joint angle deviation
RMSE is 0.1895 rad; max base translation change is 0.1309 m.

validation.json is the authoritative quality report. It explicitly contains
accepted_for_training=false. No independent MuJoCo dynamics rollout or
whole-body collision certification has been performed.

Additional trials with 5 ms internal steps preserved output sampling and
closely followed the source, but failed dynamic feasibility; they were not
selected simply for visual similarity. Euler at 5 ms also failed to converge.

Reproduce in a NEW destination:

```sh
/home/donquiheto/miniconda3/envs/m2kdr/bin/python optimize_kuabu_wbto.py \
  --output /tmp/kuabu_wbto_new_trial \
  --iterations 1500 \
  --state-weight 10 \
  --substeps 1
/home/donquiheto/miniconda3/envs/m2kdr/bin/python check_kuabu_wbto.py \
  /tmp/kuabu_wbto_new_trial
```

No training config, source trajectory or shared WBTO implementation is modified.
