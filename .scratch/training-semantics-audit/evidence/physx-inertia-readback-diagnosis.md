# PhysX inertia readback discrepancy — diagnosis

## Status

Not accepted / not reproduced through PhysX in this session. No GPU, Kit, or simulator process was started. The pytest marker named in `issue10-a48-isaac-randomization-test-failure.json` was no longer present (`/tmp/pytest-of-donquiheto/pytest-17/...`); the persisted manifests contain no raw Isaac per-body inertia arrays. Therefore the reported failing value cannot be independently recomputed from the original readback.

## Source path

- `tests/backends/test_isaaclab_physical_randomization.py:123-130` masks every positive inertia matrix component and compares per-component `env0/env2` ratios against `1.15/0.85`, with `rtol=1e-5, atol=1e-7`.
- `rl_infra/backends/isaaclab/domain_randomization.py:141-153` starts from nominal PhysX tensors and multiplies all 9 inertia components by the body mass scale. `:159-168` sets the tensors and immediately reads them back; `:200-224` exposes full readback tensors.
- `configs/sim/isaaclab/robot/go2.yaml` sets `merge_fixed_joints: true`, so imported/merged runtime inertia need not equal any single raw URDF link tensor.
- Installed primary API source, `.../omni/physics/tensors/impl/api.py` (Isaac Sim 107.3.26): `ArticulationView.get_inertias` docs at lines 2486-2507 specify float32-backed `(count,max_links,9)` column-major full tensors at each COM, expressed in rigid-body-prim coordinates. `set_inertias` at 2631-2642 takes that full tensor; `get_coms` docs say the principal-axis rotation is computed from the diagonalized inertia (`:2637-2638`) and inertia writes may update that rotation (`:2604-2605`). Thus component-wise division is not a stable way to test this conversion path when a matrix component is near zero.

## CPU-only numerical probe

The saved PhysX result was unavailable, so the probe used checked-in URDF inertia values as *source inputs*, not as claimed PhysX measurements. It parsed `assets/robots/go2/isaaclab/urdf/go2_description.urdf`, used CPU float32, scaled by 1.15 and 0.85, and modeled a matrix → symmetric eigendecomposition → reconstruction round trip. This is illustrative, not a PhysX emulator or reproduction of the failed test.

Selected output (per-component maxima use the test's positive-readback mask, `lo > 0`):

```text
FR_hip: model_positive_component_ratio_max_rel_error=3.20672989e-05;
        model_tensor_proportional_residual_rel_frobenius=8.81462256e-07;
        model_trace_ratio_rel_error=3.57627869e-07
FL_calf: model_component_ratio_max_rel_error=5.84125519e-06;
         model_tensor_proportional_residual_rel_frobenius=1.08001899e-07;
         model_trace_ratio_rel_error=1.78813934e-07
```

The FR_hip offending model component is positive and near zero (flattened matrix entry 5, approximately `1.21e-6` at the low scale); its high/low component ratio is sensitive to float32 eigensystem/reconstruction despite the small whole-tensor residual. The discrepancy is expected from conditioning: for `q=a/b`, first-order relative error is approximately `δa/a - δb/b`; as `b` approaches zero, the ratio is arbitrarily sensitive even when the absolute tensor perturbation is small. The probe demonstrates a component-ratio error above the reported threshold while the whole-tensor proportional residual and trace ratio remain below 1e-6 for a genuine URDF input. These numbers are from the CPU model only and must not be attributed to PhysX.

## Assessment

Rank 1 is an ill-conditioned assertion on individual positive off-diagonal components, not evidence by itself of a meaningful physical-scale error. A genuine mapping/frame/stale-state bug remains possible because actual per-body arrays and body/component identity were not persisted. The test therefore stays failed/open; do not change tolerance based on the reported maximum.

A better invariant is a scale-aware whole-tensor residual, e.g. `||I_hi - (1.15/0.85) I_lo||_F / ((1.15/0.85)||I_lo||_F)`, plus trace scaling (or sorted principal-moment scaling) as an independent check. This is dimensionless and avoids division by near-zero entries. The denominator is the full tensor Frobenius norm in kg·m²; a separate physical absolute residual can be reported in kg·m². A predeclared `1e-5` normalized residual bound is a reasonable *candidate* for the full float32 tensor/eigensystem round-trip: it is about 168 float32 unit roundoffs and leaves margin over a handful of 3×3 arithmetic/reconstruction operations. It is not justified for component ratios and should not be adopted until raw PhysX tensors confirm the full-path residual falls within it. Trace ratio alone is highly stable but can miss anisotropic mistakes, so pair it with the full-tensor residual.

## Exact bounded follow-up when GPU/Kit is available

Run only the existing opt-in physical-randomization acceptance path, not a training workload. Capture a durable result before assertions containing: backend/PhysX version, dtype, actual articulation body order and canonical mapping, nominal tensors, exact setter inputs for envs 0 and 2, full `get_inertias()` outputs immediately after each set, and the unchanged env-1 tensor. Include matrices reshaped with the documented column-major convention and both component values plus body/component names. Then evaluate (1) each actual tensor against its set target in scale-normalized Frobenius norm, (2) high/low proportional residual and trace ratio, (3) sorted principal moments vs requested scales, (4) mass ratio, and (5) unselected-env unchanged state. Preserve the existing strict component assertion result for comparison, but do not use its pass/fail as the sole physical criterion. If the normalized full-tensor residual exceeds the predeclared dtype/transform bound or principal-moment/trace checks fail, investigate setter/readback semantics before changing any assertion.

## Integration

The local `integration/training-semantics` ref was already at the current HEAD when checked; no merge or code changes were needed. Full SHA: `7059b4c73862df78b46d6c47006af0205ce5ef6d`.
