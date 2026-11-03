"""Opt-in bounded GPU integration, using explicitly synthetic motion data.

TRACKING_GPU_TESTS=1 HOLOMOTION_SOURCE=... pytest tests/tracking/test_gpu_lifecycle.py
These tests exercise real physics; they do not constitute real-motion acceptance.
"""
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import torch

from rl_infra.config.runtime import compose_experiment
from tests.tracking.test_hdf5_motion import make_bundle

pytestmark = pytest.mark.skipif(os.environ.get('TRACKING_GPU_TESTS') != '1',reason='opt-in CUDA physics lifecycle')


def prepare(tmp_path, *, algorithm, compile=False, graph=False, extra=(), manifest_path=None):
    source = Path(os.environ['HOLOMOTION_SOURCE'])
    tree = ET.parse(source/'assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.urdf')
    for mesh in tree.findall('.//mesh'):
        geometry = source/'holoretarget/assets/unitree_g1/meshes'/Path(mesh.get('filename')).name
        assert geometry.is_file()
        mesh.set('filename',str(geometry))
    urdf = tmp_path/'g1.urdf'
    tree.write(urdf)
    if manifest_path is None:
        manifest,_,_ = make_bundle(tmp_path)
    else:
        manifest = Path(manifest_path).resolve()
    overrides = ['experiment='+algorithm+'_g1_reference',
        'robot.urdf='+str(urdf),'motion.manifest='+str(manifest),'machine.device=cuda:0',
        'train.num_envs=2','train.budget.wall_time_s=180','train.budget.real_vector_steps=24',
        'train.budget.algorithm_updates=4','train.checkpoint_interval_s=120',
        'network.encoder_hidden=[16]','network.decoder_hidden=[16]',
        'network.world_hidden=[16]','network.critic_hidden=[16]','network.latent_dim=4',
        'observation.history_length=3','observation.future_frames=2',
        'execution.precision=fp32','execution.policy_microbatch=2',
        'execution.compile='+str(compile).lower(),'execution.capture_graph='+str(graph).lower(),
        'evaluation.enabled=true','evaluation.interval_s=120']
    if algorithm == 'supermimic':
        overrides += ['algorithm.world_model.rollout_window=2','algorithm.world_model.batch_size=2',
            'algorithm.world_model.batches_per_update=1','algorithm.replay.capacity_vector_steps=64',
            'algorithm.imagination.horizon=2','algorithm.imagination.batch_size=2',
            'algorithm.critic_minibatches=2','algorithm.critic_epochs=1',
            'algorithm.schedule.warmup_vector_steps=8','algorithm.schedule.world_only_updates=0',
            'algorithm.schedule.updates_per_vector_step=1']
    else:
        overrides += ['algorithm.ppo.rollout_steps=4','algorithm.ppo.epochs=1','algorithm.ppo.minibatches=2']
    return compose_experiment(overrides=[*overrides,*extra])


@pytest.mark.parametrize('algorithm',['supermimic','ppo'])
@pytest.mark.parametrize('compile,graph',[(False,False),(False,True),(True,False),(True,True)])
@pytest.mark.parametrize('precision',['fp32','bf16'])
def test_real_gpu_sampling_updates_checkpoint_and_complete_clip_eval(tmp_path,algorithm,compile,graph,precision):
    from rl_infra.learning.runtime.tracking.runner import run
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    archive = Path(os.environ.get('TRACKING_GPU_OUTPUT','runs/tracking-validation-20261030-matrix')).resolve()
    inputs = archive/f'{algorithm}-{precision}-compile{compile}-graph{graph}-inputs'
    inputs.mkdir(parents=True,exist_ok=False)
    experiment = prepare(inputs,algorithm=algorithm,compile=compile,graph=graph,extra=['execution.precision='+precision])
    output = archive/f'{algorithm}-{precision}-compile{compile}-graph{graph}'
    result = run(experiment,output)
    assert result['status'] == 'completed'
    assert result['policy_optimizer_steps'] > 0
    assert 0 < result['real_vector_steps'] <= 24
    assert result['real_transitions'] == result['real_vector_steps']*2
    assert result['algorithm_updates'] == 4
    assert result['physics_status']['capacity_overflow_worlds_seen'] == 0
    latest = json.loads((output/'latest_checkpoint.json').read_text())
    checkpoint = torch.load(output/latest['path'],map_location='cpu',weights_only=False)
    assert checkpoint['clock'] == latest['clock']
    # Strictly reload saved model/normalizer values into a fresh configured
    # learner. This is weights recovery, not a claim of physics-state resume.
    from rl_infra.learning.runtime.tracking.factory import load_task,make_learner
    _,motion,mdp = load_task(experiment.config,experiment.paths(),tmp_path/'restore',device='cpu')
    from omegaconf import OmegaConf
    cpu_config = OmegaConf.create(OmegaConf.to_container(experiment.config,resolve=True))
    cpu_config.execution.precision = 'fp32'
    fresh = make_learner(cpu_config,motion,mdp,device='cpu')
    fresh.pi.load_state_dict(checkpoint['pi'],strict=True)
    fresh.critic.load_state_dict(checkpoint['critic'],strict=True)
    for key,value in fresh.pi.state_dict().items():
        torch.testing.assert_close(value,checkpoint['pi'][key],rtol=0,atol=0)
    assert any(p.suffix == '.pt' for p in (output/'checkpoints').iterdir())
    assert list((output/'tensorboard').glob('events.out.tfevents.*'))
    evaluation = json.loads((output/'evaluation/final.json').read_text())
    assert evaluation['complete']
    assert evaluation['planned_transitions'] == [63,63]
    assert not (output/'training_error.json').exists()
    assert (output/'policy_export/policy.pt').is_file()
    if not compile and not graph and precision == 'fp32':
        resumed = prepare(inputs,algorithm=algorithm,extra=[
            'train.resume_mode=episode_boundary','train.checkpoint='+str(output/latest['path']),
            'train.budget.algorithm_updates=6'])
        resumed_output = archive/f'{algorithm}-episode-boundary-resume'
        continued = run(resumed,resumed_output)
        assert continued['algorithm_updates'] == 6
        assert continued['policy_optimizer_steps'] > result['policy_optimizer_steps']
        assert continued['real_vector_steps'] > result['real_vector_steps']
        if algorithm == 'supermimic':
            saved = torch.load(resumed_output/'checkpoints/final.pt',map_location='cpu',weights_only=False)
            assert saved['replay']['break_after'].any()


def test_physical_transition_preserves_pre_reset_next_state_and_all_boundaries(tmp_path):
    from rl_infra.backends.mujoco_warp.tracking import WarpTrackingBackend
    from rl_infra.environment.task.reference_tracking.mdp import unflatten_state
    from rl_infra.learning.action.reference_tracking import transform
    from rl_infra.learning.runtime.tracking.factory import load_task
    experiment = prepare(tmp_path,algorithm='ppo')
    c = experiment.config
    model,motion,mdp = load_task(c,experiment.paths(),tmp_path/'models',device='cuda:0')
    env = WarpTrackingBackend(model,motion,mdp,2,device='cuda:0',capture_graph=False,
        max_episode_steps=1,control_substeps=c.sim.control_substeps,execution_clip=.05)
    frame = motion.clip_end-1
    env.reset(torch.arange(2,device='cuda:0'),frames=frame)
    raw = torch.ones(2,29,device='cuda:0')
    context = env.xi.clone()
    expected_action,expected_target = transform(raw,context,execution_clip=.05)
    transition = env.step(raw)
    torch.testing.assert_close(transition['raw_action'],raw)
    torch.testing.assert_close(transition['executed_action'],expected_action)
    torch.testing.assert_close(transition['pd_target'],expected_target)
    assert transition['truncated'].all() and transition['clip_end'].all() and transition['reset'].all()
    torch.testing.assert_close(transition['s1'],transition['next_state'])
    torch.testing.assert_close(transition['f'],frame)
    reward = mdp.reward(unflatten_state(transition['s1']),frame+1,expected_action,transition['a_prev'])
    torch.testing.assert_close(transition['r'],reward)
    assert (env.f < motion.clip_end[motion.clip_id[env.f]]).all()


def test_evaluation_preserves_training_rng_and_policy(tmp_path):
    from rl_infra.learning.runtime.tracking.factory import load_task, make_learner
    from rl_infra.learning.runtime.tracking.runner import evaluate
    experiment = prepare(tmp_path, algorithm='supermimic')
    c = experiment.config
    model, motion, mdp = load_task(c, experiment.paths(), tmp_path/'model', device=c.machine.device)
    learner = make_learner(c, motion, mdp, device=c.machine.device)
    before = {key:value.clone() for key,value in learner.pi.state_dict().items()}
    cpu_rng = torch.random.get_rng_state().clone()
    gpu_rng = torch.cuda.get_rng_state(c.machine.device).clone()
    result = evaluate(c, model, motion, mdp, learner.pi)
    assert result['complete']
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    assert torch.equal(gpu_rng, torch.cuda.get_rng_state(c.machine.device))
    for key, value in learner.pi.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
