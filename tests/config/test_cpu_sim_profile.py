from pathlib import Path
import pytest
from rl_infra.config.experiment import compose_experiment,ConfigurationError
from rl_infra.config.cpu_sim import resolve_cpu_sim

ROOT=Path(__file__).resolve().parents[2]


def test_cpu_evaluation_resolves_physics_without_rewriting_training_sim():
    c=compose_experiment(overrides=['experiment=mimic_control_transition']).config
    profile=resolve_cpu_sim(c,ROOT)
    assert (profile.engine,profile.executor,profile.physics_dt)==('mujoco','cpu',.002)
    assert c.sim.engine=='isaaclab'
    assert profile.asset_manifest==c.sim.robot.models.mujoco.asset_manifest


def test_cpu_profile_cannot_silently_start_training():
    with pytest.raises(ConfigurationError,match='evaluation-only'):
        compose_experiment(overrides=['sim=mujoco/cpu'])


@pytest.mark.parametrize('extra',['typo: 1','physics_dt: .inf','executor: warp'])
def test_cpu_profile_rejects_unknown_or_incompatible_execution(tmp_path,extra):
    c=compose_experiment().config
    p=tmp_path/'cpu.yaml'
    s=(ROOT/'configs/sim/mujoco/cpu.yaml').read_text()
    key=extra.split(':')[0]
    s='\n'.join(line for line in s.splitlines() if not line.startswith(key+':'))+'\n'+extra+'\n'
    p.write_text(s)
    with pytest.raises(ConfigurationError):resolve_cpu_sim(c,ROOT,p)
