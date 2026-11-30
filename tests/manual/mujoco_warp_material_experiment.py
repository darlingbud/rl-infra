"""Controlled MuJoCo Warp sliding test for the material mapping ticket.

Run with:
    conda run -n env_isaaclab env PYTHONPATH=. python \
      tests/manual/mujoco_warp_material_experiment.py

The output is raw, bounded experiment evidence, not a training acceptance run.
"""

import json
from pathlib import Path

import mujoco
import mujoco_warp
import torch
import warp as wp

from rl_infra.learning.dr.material import map_physx_friction_to_mujoco_sliding


GRAVITY_M_S2 = 9.81
TIMESTEP_S = 0.001
DURATION_S = 0.1
INITIAL_VELOCITY_M_S = 2.0
DISPLACEMENT_TOLERANCE_M = 0.001
OUTPUT = Path(
    ".scratch/training-semantics-audit/evidence/"
    "mujoco-warp-material-friction.json"
)


def _run_sliding_trial(sliding_friction):
    xml = f"""<mujoco>
      <option timestep="{TIMESTEP_S}" gravity="0 0 -{GRAVITY_M_S2}"
              integrator="implicitfast" cone="elliptic"/>
      <worldbody>
        <geom name="floor" type="plane" size="0 0 1"
              friction="1 0.005 0.0001" priority="0"/>
        <body name="slider" pos="0 0 0.1">
          <freejoint/>
          <geom name="slider_geom" type="box" size="0.2 0.1 0.1"
                mass="1" friction="{sliding_friction} 0.005 0.0001"
                priority="1" condim="3"/>
        </body>
      </worldbody>
    </mujoco>"""
    host_model = mujoco.MjModel.from_xml_string(xml)
    host_data = mujoco.MjData(host_model)
    model = mujoco_warp.put_model(host_model)
    data = mujoco_warp.put_data(
        host_model, host_data, nworld=1, nconmax=32, njmax=64)
    qpos = wp.to_torch(data.qpos)
    qvel = wp.to_torch(data.qvel)
    qpos[0] = torch.tensor(
        [0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0], device="cuda")
    qvel[0, 0] = INITIAL_VELOCITY_M_S
    mujoco_warp.forward(model, data)
    for _ in range(round(DURATION_S / TIMESTEP_S)):
        mujoco_warp.step(model, data)
    torch.cuda.synchronize()
    displacement = float(qpos[0, 0].item())
    expected = (
        INITIAL_VELOCITY_M_S * DURATION_S
        - 0.5 * sliding_friction * GRAVITY_M_S2 * DURATION_S**2
    )
    return {
        "sliding_friction": sliding_friction,
        "displacement_m": displacement,
        "expected_coulomb_displacement_m": expected,
        "absolute_error_m": abs(displacement - expected),
        "final_velocity_m_s": float(qvel[0, 0].item()),
    }


def main():
    wp.init()
    raw_samples = torch.tensor([0.6, 1.0], dtype=torch.float64)
    mapped = map_physx_friction_to_mujoco_sliding(
        raw_samples, physx_ground_friction=0.8,
        robot_combine_mode="multiply", ground_combine_mode="multiply",
    )
    trials = [_run_sliding_trial(float(mu)) for mu in mapped.tolist()]
    if any(row["absolute_error_m"] > DISPLACEMENT_TOLERANCE_M for row in trials):
        raise RuntimeError(
            f"Controlled friction experiment exceeded the predeclared "
            f"{DISPLACEMENT_TOLERANCE_M:g} m tolerance: {trials}"
        )
    if not trials[1]["displacement_m"] < trials[0]["displacement_m"]:
        raise RuntimeError("Higher sliding friction did not reduce displacement")

    evidence = {
        "status": "measured",
        "experiment": "1 kg block sliding on fixed plane",
        "backend": "MuJoCo Warp CUDA",
        "physics": {
            "gravity_m_s2": GRAVITY_M_S2,
            "timestep_s": TIMESTEP_S,
            "duration_s": DURATION_S,
            "initial_velocity_m_s": INITIAL_VELOCITY_M_S,
            "block_half_size_m": [0.2, 0.1, 0.1],
            "block_mass_kg": 1.0,
            "contact_dimension": 3,
            "robot_geom_priority": 1,
            "floor_geom_priority": 0,
        },
        "mapping_input": {
            "static_dynamic_friction": raw_samples.tolist(),
            "physx_ground_friction": 0.8,
            "physx_robot_combine_mode": "multiply",
            "physx_ground_combine_mode": "multiply",
            "mapped_mujoco_sliding_friction": mapped.tolist(),
        },
        "tolerance": {
            "displacement_absolute_m": DISPLACEMENT_TOLERANCE_M,
            "basis": (
                "Predeclared 1 mm absolute displacement tolerance for the "
                "0.1 s, 1 ms-step Coulomb analytic comparison; this exceeds "
                "the observed sub-millimetre integration/contact residual."
            ),
        },
        "trials": trials,
        "versions": {
            "mujoco": mujoco.__version__,
            "mujoco_warp": mujoco_warp.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "not_measured": [
            "Isaac Lab/PhysX controlled sliding response",
            "static breakaway force",
            "restitution",
            "robot self-collision",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
