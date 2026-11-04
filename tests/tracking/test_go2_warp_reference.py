"""Real Board54 geometry, data preservation and parameterized learning contract."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_infra.config.runtime import compose_experiment
from rl_infra.learning.runtime.tracking.factory import load_task, make_learner
from rl_infra.environment.task.reference_tracking.mdp import flatten_state, unflatten_state, normalize_xi
from rl_infra.environment.task.reference_tracking.rotations import quat_to_mat


@pytest.fixture(scope='module')
def task(tmp_path_factory):
    torch.set_num_threads(1)
    e = compose_experiment(overrides=['experiment=supermimic_go2_warp54', 'execution.precision=fp32',
        'execution.compile=false', 'train.num_envs=2', 'algorithm.replay.capacity_vector_steps=64',
        'network.encoder_hidden=[16]', 'network.decoder_hidden=[16]', 'network.world_hidden=[16]',
        'network.critic_hidden=[16]'])
    model, motion, mdp = load_task(e.config, e.paths(), tmp_path_factory.mktemp('go2-warp'), device='cpu')
    return e, model, motion, mdp


def test_all54_preserve_named_joints_velocities_and_fk(task):
    e, model, motion, mdp = task
    assert (model.nq,model.nv,model.nu) == (19,18,12)
    assert len(motion.names) == 54 and motion.num_frames == 18477
    manifest = Path(e.paths()['motion.manifest'])
    index = json.loads(manifest.read_text())
    for i, clip in enumerate(index['clips']):
        with np.load(manifest.parent/clip['path']/'motion.npz') as z:
            start, end = int(motion.clip_start[i]), int(motion.clip_end[i])+1
            order = [list(z['joint_names']).index(n) for n in e.config.robot.joint_names]
            torch.testing.assert_close(motion.q[start:end], torch.from_numpy(z['joint_pos'][:,order]).float(), rtol=0, atol=0)
            torch.testing.assert_close(motion.qd[start:end], torch.from_numpy(z['joint_vel'][:,order]).float(), rtol=0, atol=0)
            # Compare FK to source body geometry before normalizing initial XY/yaw.
            p, R = torch.from_numpy(z['body_pos_w'][:,0]).float(), quat_to_mat(torch.from_numpy(z['body_quat_w'][:,0]).float())
            v, w = (torch.from_numpy(z[k][:,0]).float() for k in ('body_lin_vel_w','body_ang_vel_w'))
            q = motion.q[start:end]; qd = motion.qd[start:end]
            actual = mdp.kin.forward(p,R,v,w,q,qd)
            # Native contact frames are 2 mm behind the URDF foot origins.
            # Apply that declared frame change, then retain the exact FK check.
            expected_body = torch.from_numpy(z['body_pos_w']).float().clone()
            foot_rotation = quat_to_mat(torch.from_numpy(z['body_quat_w'][:,1:]).float())
            expected_body[:,1:] += (foot_rotation @ torch.tensor([-.002,0.,0.])[...,None]).squeeze(-1)
            assert (actual[0]-expected_body).abs().max() < 1e-5
            assert (actual[1]-quat_to_mat(torch.from_numpy(z['body_quat_w']).float())).abs().max() < 1e-5
            # Root velocities undergo only the declared initial heading rotation.
            from rl_infra.environment.task.reference_tracking.rotations import yaw_mat
            Ht = yaw_mat(R[:1]).transpose(-1,-2)
            torch.testing.assert_close(motion.root_v[start:end], (Ht@v.unsqueeze(-1)).squeeze(-1))
            torch.testing.assert_close(motion.root_w[start:end], (Ht@w.unsqueeze(-1)).squeeze(-1))
    assert torch.all(motion.future_frames(motion.clip_end,10) == motion.clip_end[:,None])


def test_robot_dimensions_and_world_model_gradients(task):
    e, _, motion, mdp = task
    learner = make_learner(e.config,motion,mdp,device='cpu')
    assert mdp.obs_dim == 42
    assert learner.pi.enc[0].in_features == 390
    assert learner.pi.dec[0].in_features == 452
    assert learner.pi.dec[-1].out_features == 12
    assert learner.wm.in_dim == 65 and learner.wm.net[-1].out_features == 36
    assert learner.critic.net[0].in_features == 479
    f = torch.tensor([0,1]); state = motion.ref_state(f)
    flat = flatten_state(state)
    assert flat.shape == (2,37)
    for a,b in zip(state,unflatten_state(flat)):
        torch.testing.assert_close(a,b)
    xi = torch.zeros(2,16);xi[:,0] = 1
    a = torch.zeros(2,12,requires_grad=True)
    predicted = learner.wm.step(state,a,normalize_xi(xi))
    # Zero output initialization reproduces the input state before any fitting.
    for x,y in zip(predicted,state): torch.testing.assert_close(x,y)
    sum(t.sum() for t in predicted).backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    observation = mdp.obs(state,a.detach(),xi,f)
    assert observation.shape == (2,42)
    assert learner.pi(observation[:,None].expand(-1,10,-1),motion.goal(f,10)).shape == (2,12)
    assert learner.buffer.data['s'].shape[-1] == 37
    assert learner.buffer.data['xi'].shape[-1] == 16


def test_go2_nominal_pd_mapping(task):
    from rl_infra.learning.action.reference_tracking import transform
    from rl_infra.environment.task.reference_tracking.robot import reference_robot
    p = reference_robot('go2_12dof_reference')
    raw = torch.full((2,12),25.);xi = torch.zeros(2,16);xi[:,1:13]=.01
    executed,target = transform(raw,xi,robot_name='go2_12dof_reference')
    torch.testing.assert_close(executed,torch.full_like(raw,20.))
    torch.testing.assert_close(target,(torch.tensor(p['default_q'])+.01+20*torch.tensor(p['action_scale'])).expand_as(target))


def test_reference_identity_rejects_changed_npz(tmp_path):
    import shutil
    from rl_infra.environment.motion.reference_board import read_board_manifest
    from rl_infra.environment.task.reference_tracking.robot import GO2_JOINT_NAMES
    original = Path('assets/motions/board_actions54/dataset_manifest.json')
    d = json.loads(original.read_text());d['clips'] = d['clips'][:1]
    clip = d['clips'][0]
    d['clip_count'],d['total_frames'] = 1,clip['frame_count']
    shutil.copytree(original.parent/clip['path'],tmp_path/clip['path'])
    path = tmp_path/'dataset_manifest.json';path.write_text(json.dumps(d))
    read_board_manifest(path,joint_names=GO2_JOINT_NAMES,minimum_frames=44)
    with (tmp_path/clip['path']/'motion.npz').open('ab') as f: f.write(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):
        read_board_manifest(path,joint_names=GO2_JOINT_NAMES,minimum_frames=44)


def test_formal_go2_recipe_preserves_g1_learning_schedule():
    from omegaconf import OmegaConf
    g1 = compose_experiment(overrides=['experiment=supermimic_g1_holomotion']).config
    go2 = compose_experiment(overrides=['experiment=supermimic_go2_warp54']).config
    for group in ['network','algorithm','observation','normalization','execution','train']:
        assert OmegaConf.to_container(g1[group]) == OmegaConf.to_container(go2[group])
    assert go2.sim.backend == 'mujoco_warp'


def test_standard_keypoints_match_board_urdf_without_hidden_correction(tmp_path):
    e=compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic'])
    _,motion,mdp=load_task(e.config,e.paths(),tmp_path,device='cpu')
    index=json.loads(Path(e.paths()['motion.manifest']).read_text())
    for i,clip in enumerate(index['clips']):
        with np.load(Path(e.paths()['motion.manifest']).parent/clip['path']/'motion.npz') as z:
            order=[list(z['joint_names']).index(n) for n in e.config.robot.joint_names]
            state=(torch.from_numpy(z['body_pos_w'][:,0]).float(),quat_to_mat(torch.from_numpy(z['body_quat_w'][:,0]).float()),
                   torch.from_numpy(z['body_lin_vel_w'][:,0]).float(),torch.from_numpy(z['body_ang_vel_w'][:,0]).float(),
                   torch.from_numpy(z['joint_pos'][:,order]).float(),torch.from_numpy(z['joint_vel'][:,order]).float())
            actual=mdp.kin.forward(*state)[0]
            expected=torch.from_numpy(z['body_pos_w']).float()
            assert (actual-expected).abs().max() < 1e-5


def test_go2_ppo_uses_robot_dimensions_and_performs_real_rollout_update(tmp_path):
    e=compose_experiment(overrides=['experiment=ppo_go2_warp54_mimic','execution.precision=fp32',
        'train.num_envs=2','observation.history_length=2','observation.future_frames=2',
        'network.encoder_hidden=[16]','network.decoder_hidden=[16]','network.critic_hidden=[16]',
        'network.world_hidden=[16]','algorithm.ppo.minibatches=2','algorithm.ppo.epochs=1',
        'execution.policy_microbatch=2'])
    _,motion,mdp=load_task(e.config,e.paths(),tmp_path,device='cpu')
    learner=make_learner(e.config,motion,mdp,device='cpu')
    f=torch.tensor([0,1]);state=motion.ref_state(f);xi=torch.zeros(2,16);xi[:,0]=1
    goal=motion.goal(f,2);history=mdp.obs(state,torch.zeros(2,12),xi,f)[:,None].expand(-1,2,-1)
    critic_input=learner.critic_input(state,f,xi)
    assert learner.log_std.shape==(12,) and learner.pi.goal_norm.mean.numel()==78
    assert critic_input.shape[-1]==learner.critic.norm.mean.numel()
    with torch.no_grad():
        dist=learner.distribution(history,goal);action=dist.sample();value=learner.critic(critic_input)
        sample=dict(history=history,goal=goal,critic_input=critic_input,sampled_action=action,
                    log_probability=dist.log_prob(action).sum(-1),value=value,next_value=value+.1,
                    reward=torch.tensor([.1,.2]),terminated=torch.zeros(2,dtype=torch.bool),
                    ended=torch.zeros(2,dtype=torch.bool),std=dist.scale,mean=dist.loc)
        rollout={k:v[None].expand(2,*v.shape).clone() for k,v in sample.items()}
    before=learner.pi.dec[-1].weight.detach().clone()
    learner.update(rollout)
    assert not torch.equal(before,learner.pi.dec[-1].weight)
    assert all(torch.isfinite(p).all() for p in learner.parameters())
