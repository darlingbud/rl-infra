"""Local Unitree MuJoCo DDS validation. Never a real-robot controller."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np

SDK_NAMES = [f'{leg}_{part}_joint' for leg in ('FR','FL','RR','RL')
             for part in ('hip','thigh','calf')]

# Stand/transition PD, shared with the physical commissioning entry point. The
# RL phase switches to the exported kp/kd once the reference is engaged.
STAND_PD = (60., 5.)

# The canonical standing stance of the motion packages, in SDK joint order:
# hip 0 / thigh 0.78 / calf -1.43 in every leg. It is the home keyframe of the versioned robot
# asset (assets/robots/go2/mujoco/model/go2.xml, base 0.325828305 m; the mujoco_grounded variant
# shares the joint angles with base 0.3442008054990361 m), every recorded clip is expected to
# start from it, and the local simulator's spawn pose is synced to it. Changing it changes the
# stand phase of both the SDK and the physical commissioning sequences, so update the asset first.
STAND_JOINTS = [0., 0.78, -1.43] * 4
STAND_TOLERANCE_RAD = 0.02


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def joint_maps(names):
    if len(names)!=12 or set(names)!=set(SDK_NAMES):
        raise ValueError('Expected twelve unique Go2 joints')
    return ([names.index(n) for n in SDK_NAMES], [SDK_NAMES.index(n) for n in names])


def write_shadow_state(path, **payload):
    """Atomically publish the latest per-tick policy state for rl_infra.cli.shadow_view."""
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(payload))
    temporary.replace(path)


def stance_deviation(joints, names):
    """Largest per-joint gap between a pose and the canonical stance, for the given joint order."""
    values=np.asarray(joints,float)
    reference=np.array([STAND_JOINTS[SDK_NAMES.index(n)] for n in names])
    if values.shape != reference.shape:
        raise ValueError(f'expected {reference.shape[0]} joints, got {values.shape}')
    return float(np.abs(values-reference).max())


def warn_if_clip_off_stance(joints, names, label='clip frame 0'):
    """Report (never fail) a clip that does not start from the canonical stance."""
    deviation=stance_deviation(joints,names)
    if deviation > STAND_TOLERANCE_RAD:
        print(f'[stand-check] warning: {label} is {deviation:.3f} rad away from the canonical '
              f'stance (hip 0 / thigh 0.78 / calf -1.43); every clip is expected to start standing '
              f'there. Replay still uses the clip as recorded - fix the clip or record its lead-in.',
              file=sys.stderr)
    return deviation


def joint_target(reference, raw, config):
    from rl_infra.policy.actions import action_target
    raw=np.asarray(raw)
    if raw.shape!=(12,) or not np.isfinite(raw).all():
        raise ValueError('Invalid policy output')
    return action_target(raw,reference,SimpleNamespace(**config['action']),config['lower'],config['upper'])


def sim_state_kwargs(builder, position, velocity):
    """额外的仿真状态（base 位置/世界线速度）只给声明需要的构造器。

    模仿类构造器（ActorObservation）不接受这两个量，也不该被影响：只有
    `accepts_sim_state = True` 的部署包构造器（sdk_deploy.DeployObservation）会收到。
    """
    if not getattr(builder, 'accepts_sim_state', False):
        return {}
    return dict(base_pos=position, base_lin_vel_w=velocity)


def residual_ramp(step, dt, seconds):
    """部署端残差加载系数 0 → 1（smoothstep），seconds<=0 时直接返回 1。

    训练时策略总是从"已经收敛到参考"的状态起步（RSI 把机器人放到参考姿态、速度为零），
    而部署端在站立→RL 交接的那一帧就把残差**全量**加到参考上：这一下的力矩跳变会让部分
    动作（大幅重心变化那类）直接失稳 —— 实测同一条策略时而 0.02 rad、时而 0.5 rad，
    且误差都在第 8 帧（0.16 s）起飞。把残差按秒数斜坡加载即消除这个瞬态。
    """
    if seconds <= 0:
        return 1.0
    x = min(1.0, max(0.0, float(step) * float(dt) / float(seconds)))
    return x * x * (3.0 - 2.0 * x)


def prepare(args):
    # Runs only in m2kdr, which already has MuJoCo/OmegaConf/ONNX Runtime.
    from omegaconf import OmegaConf
    from rl_infra.cli.sim2sim import prepare as inspect
    from rl_infra.motions.loop import effective_loop, runtime_reference_arrays, viewing_loop
    c,motion,asset,metadata,_,parity=inspect(args.model.resolve(),args.project_root.resolve())
    joint_maps(metadata['joint_names'])
    if any(n in c.observation.actor_terms for n in ('motion_anchor_position','base_lin_vel')):
        raise ValueError('LowState alone cannot supply actor position/linear velocity observations')
    if c.action.kind != 'reference_residual' or c.action.squash not in ('tanh','none'):
        raise ValueError('Only reference_residual with tanh or none is supported')
    loop_mode,loop_dwell,viewing_changes=viewing_loop(
        c.motion.loop_mode,c.motion.loop_stationary_s,args.loop_mode,args.loop_stationary_s)
    loop=effective_loop(motion,loop_mode,loop_dwell,motion_config=c.motion)
    # A one-shot clip is playable: the runtime clock clamps on the final frame instead of
    # wrapping, so the reference ends in a hold (including any configured dwell). A one-shot
    # clip may therefore carry a net displacement - an extended walk advances every cycle and
    # the robot simply ends up where the reference ends. Cycle transforms only matter when the
    # clock has to wrap, so they are still refused for `repeat`.
    wraps = loop['mode'] == 'repeat'
    transformed = any(loop.get('cycle_translation_w',[0,0,0])) or bool(loop.get('cycle_yaw_rad',0))
    if loop['mode'] not in ('repeat','none') or (wraps and transformed):
        raise ValueError('SDK validation requires a closed loop or a one-shot clip; a repeat '
                         'loop with cycle transforms has no runtime implementation')
    names=metadata['joint_names']
    from rl_infra.policy.gains import resolve_gain
    lo=np.array([asset['joints'][n]['lower'] for n in names]); hi=np.array([asset['joints'][n]['upper'] for n in names])
    center=(lo+hi)/2; half=(hi-lo)*c.robot.soft_joint_limit_factor/2
    # File is reproducible runtime metadata; no edits to the signed export.
    runtime=dict(model=str(args.model.resolve()),motion=str((args.project_root/c.motion.bundle).resolve()),
                 observation=OmegaConf.to_container(c.observation,resolve=True),names=names,
                 action=OmegaConf.to_container(c.action,resolve=True),
                 base=motion.arrays['body_names'].tolist().index(asset['base_body_name']),
                 dt=metadata['control_dt'],horizon_s=c.task.episode_length_s,
                 scale=metadata['action']['scale'],kp=resolve_gain(c.robot.stiffness,names),kd=resolve_gain(c.robot.damping,names),
                 lower=(center-half).tolist(),upper=(center+half).tolist(),parity_max_abs_error=parity,
                 manifest_sha256=digest(args.model/'export_manifest.json'),motion_hashes=motion.hashes,
                 loop=loop)
    runtime['action']['scale'] = metadata['action']['scale']
    if viewing_changes:
        runtime['viewing_override'] = {
            'changes': viewing_changes,
            'scope': ('display/replay only: the export, its saved configuration and the trained '
                      'policy contract are unchanged'),
            'note': 'the policy was trained under the training values; this is not a validation result'}
    attach_foot_asset(runtime,c,asset,args.project_root)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    reference_path = args.output.parent/'runtime_reference.npz'
    if reference_path.exists():
        raise FileExistsError(reference_path)
    reference_arrays=runtime_reference_arrays(motion,loop)
    np.savez(reference_path,**reference_arrays)
    runtime['runtime_reference_sha256'] = digest(reference_path)
    args.output.write_text(json.dumps(runtime,indent=2)+'\n')
    # Reporting only; the runtime contract and the signed export stay untouched.
    warn_if_clip_off_stance(np.asarray(reference_arrays['joint_pos'],float)[0],names)


def attach_foot_asset(runtime, config, asset, root):
    from rl_infra.policy.foot_kinematics import FOOT_TERMS
    from rl_infra.artifacts.robot_asset import contained
    if set(config.observation.actor_terms) & FOOT_TERMS:
        urdf = contained((root/config.robot.asset_manifest).parent,asset['entrypoint']).resolve()
        runtime['foot_urdf'] = str(urdf)
        runtime['foot_urdf_sha256'] = digest(urdf)


def package_path(base,value):
    """Resolve a runtime model/motion path relative to the runtime.json directory.

    Absolute paths keep their exact meaning. Relative paths make a self-contained
    package (policy.onnx + runtime.json + runtime_reference.npz [+ motion/]) movable:
    the folder can be handed over and run from any working directory.
    """
    value=Path(value)
    return value if value.is_absolute() else (base/value)


def load_runtime(path):
    import onnxruntime as ort
    from rl_infra.backends.mujoco.observations import ActorObservation
    from rl_infra.artifacts.robot_asset import contained
    c=json.loads(path.read_text()); folder=package_path(path.parent,c['model'])
    if digest(folder/'export_manifest.json') != c['manifest_sha256']:
        raise ValueError('Export manifest changed')
    manifest=json.loads((folder/'export_manifest.json').read_text())
    for name,sha in manifest['files'].items():
        if digest(contained(folder,name)) != sha: raise ValueError('Export changed: '+name)
    for name,sha in c['motion_hashes'].items():
        if digest(contained(package_path(path.parent,c['motion']),name)) != sha: raise ValueError('Motion changed: '+name)
    reference_path = path.parent/'runtime_reference.npz'
    if digest(reference_path) != c['runtime_reference_sha256']:
        raise ValueError('Runtime reference changed')
    r=dict(np.load(reference_path,allow_pickle=False))
    options=ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
    policy=ort.InferenceSession(str(folder/'policy.onnx'),options,providers=['CPUExecutionProvider'])
    urdf = c.get('foot_urdf')
    if urdf is not None and digest(Path(urdf)) != c['foot_urdf_sha256']:
        raise ValueError('Foot observation URDF changed')
    # Runtimes written before the loop was recorded are closed loops by definition.
    recorded=c.get('loop')
    builder=ActorObservation(SimpleNamespace(**c['observation']),r,c['names'],
        control_dt=c['dt'],horizon_s=c['horizon_s'],base_index=c['base'],continuous=True,
        periodic=True if recorded is None else recorded.get('mode')=='repeat')
    samples=np.load(folder/'parity_samples.npz',allow_pickle=False)
    np.testing.assert_allclose(policy.run(None,{'observation_history':samples['observations']})[0],
                               samples['actions'],rtol=1e-4,atol=1e-5)
    return c,r,policy,builder


def _prepare_segment(export_dir):
    """Prepare one ONNX export directory into a temporary runtime, for direct chaining.

    prepare needs MuJoCo/OmegaConf (the mujoco environment) while the controller runs in
    the deploy environment, so the work is delegated to a subprocess in that interpreter.
    Callers may therefore pass plain export directories (as produced by export_onnx) and
    the runtime lands in a throwaway directory whose runtime_reference.npz sits next to
    runtime.json, which is what load_runtime expects.
    """
    import os, subprocess, tempfile
    root=Path(__file__).resolve().parents[2]
    python=os.environ.get('SIM2REAL_MUJOCO_PYTHON',
                          str(Path.home()/'miniconda3/envs/m2kdr/bin/python'))
    if not Path(python).is_file():
        raise RuntimeError('ONNX-directory segments need the mujoco interpreter for prepare; '
                           'set SIM2REAL_MUJOCO_PYTHON (default ~/miniconda3/envs/m2kdr/bin/python)')
    target=Path(tempfile.mkdtemp(prefix='sdk_segment_'))/'runtime.json'
    env=dict(os.environ)
    env['PYTHONPATH']=str(root)+os.pathsep+env.get('PYTHONPATH','')
    result=subprocess.run([python,'-B','-m','rl_infra.cli.sdk_validate','prepare',
                           str(Path(export_dir).resolve()),'--project-root',str(root),
                           '--output',str(target)],env=env,capture_output=True,text=True)
    if result.returncode!=0 or not target.is_file():
        raise RuntimeError('segment prepare failed for '+str(export_dir)+':\n'
                           +(result.stderr or result.stdout)[-800:])
    return target


def _segment_paths(args):
    """Segment entries for the positional runtime and --sequence, in order.

    Every entry may be either a prepared runtime.json (its directory must already hold
    runtime_reference.npz) or a plain ONNX export directory, which is prepared on the fly.
    """
    # Diagnostics that build their own namespace may omit the segment flags entirely.
    entries=[str(args.runtime)]+[entry.strip() for entry in str(getattr(args,'sequence','')).split(',') if entry.strip()]
    paths=[]
    for entry in entries:
        path=Path(entry)
        if path.is_dir():
            if not (path/'policy.onnx').is_file():
                raise FileNotFoundError(f'{entry}: neither a runtime.json nor an ONNX export directory')
            paths.append(_prepare_segment(path))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(entry)
    return paths


def _check_segment_contract(first,other,path):
    """Every segment feeds the same Actor contract; incompatible runtimes must fail loudly."""
    for name in ('names','base','dt','horizon_s'):
        if first[name]!=other[name]:
            raise ValueError(f'Segment contract mismatch ({name}) at {path}')
    if first['scale']!=other['scale'] or list(first['lower'])!=list(other['lower']) or list(first['upper'])!=list(other['upper']):
        raise ValueError(f'Segment action contract differs at {path}')
    for name in ('kp','kd'):
        if list(first[name])!=list(other[name]):
            raise ValueError(f'Segment {name} differs at {path}; per-segment gains are not implemented')
    if dict(first['observation'])!=dict(other['observation']):
        raise ValueError(f'Segment observation contract differs at {path}')


def off_stance_segments(segments,tolerance=STAND_TOLERANCE_RAD):
    """Segments whose clip does not start and end at the canonical stance.

    Chaining assumes every clip begins and ends at the stance so the robot can hand over without
    a pose jump. A clip recorded mid-motion breaks that: the policy is asked to reach a half-way
    reference on the first tick (dance_c5_pawcircle lifts the front-right leg 0.326 rad at frame
    0, dance_e1_turn2step and dance_e4_spin end 0.30+ rad away), which destabilises the legs.
    Single-segment playback keeps working because nothing is handed over.
    """
    offenders=[]
    for index,(config,reference,_,_) in enumerate(segments):
        joints=np.asarray(reference['joint_pos'],float)
        if joints.ndim!=2 or len(joints)<1 or len(config['names'])!=joints.shape[1]:
            continue
        first=stance_deviation(joints[0],config['names'])
        last=stance_deviation(joints[-1],config['names'])
        if first>tolerance or last>tolerance:
            offenders.append(dict(index=index,motion=str(config.get('motion')),first=first,last=last))
    return offenders


def segment_cycle_counts(value):
    """Per-segment cycle counts from a scalar or a comma list.

    A short list reuses its last entry for the remaining segments, so `8,4,4,1` expands to
    `8,4,4,1,1,1,...`. One entry per *block* is what turns repeated segments into a single
    continuous run: the reference keeps cycling inside one segment instead of N separate
    stance handovers (each of which restarts from rest).
    """
    counts=[]
    for token in str(value).split(','):
        token=token.strip()
        if not token: continue
        if not token.isdigit() or int(token)<1:
            raise ValueError('segment-cycles entries must be positive integers, got '+repr(token))
        counts.append(int(token))
    if not counts: raise ValueError('segment-cycles needs at least one entry')
    return counts


def segment_cycles_at(args,index):
    """Cycle count for one segment index; lists shorter than the sequence reuse their last entry."""
    counts=segment_cycle_counts(getattr(args,'segment_cycles','1'))
    return counts[min(index,len(counts)-1)]


def _segment_steps(args,config,reference,index=0):
    """Segment length as an integer number of reference cycles (or an explicit second count)."""
    dt=config['dt']
    if getattr(args,'segment_seconds',0.)>0:
        return max(1,int(round(args.segment_seconds/dt)))
    period=(config.get('loop') or {}).get('period_s')
    if not period or period<=0:
        period=len(reference['joint_pos'])*dt
    return max(1,int(round(segment_cycles_at(args,index)*period/dt)))


def reference_beat_phase(reference,sample_dt,min_gap_s=0.25,relative=0.6):
    """First action beat of a clip, in seconds measured from its first frame.

    The beat is the first local maximum of the across-joint activity, i.e. the moment the whole
    body reaches an extreme of the motion. Every clip in the current library starts and ends at
    the canonical stance, so this phase is a per-clip constant: it is what phase alignment uses
    to keep the beat spacing of consecutive segments even. Returns 0 when no clear beat exists
    (continuous motions such as crawling), which disables alignment for that segment only.
    """
    joints=np.asarray(reference['joint_pos'],float)
    if joints.ndim!=2 or len(joints)<3:
        return 0.
    activity=joints.std(1); activity=activity-activity.mean()
    peak=float(activity.max())
    # 绝对地板：纯静止的片段经中心化后只剩 1e-16 级舍入噪声，不能当成节拍。
    floor=1e-9
    if not np.isfinite(peak) or peak<=floor:
        return 0.
    gap=max(1,int(round(min_gap_s/sample_dt)))
    threshold=max(relative*peak,floor)
    beats=[]
    for index in range(1,len(activity)-1):
        if (activity[index]>=activity[index-1] and activity[index]>=activity[index+1]
                and activity[index]>threshold):
            if not beats or index-beats[-1]>=gap: beats.append(index)
    return beats[0]*sample_dt if beats else 0.


def beat_wait_s(now,first_beat_phase,grid_s,anchor):
    """Seconds to hold the stance so (now+wait+first_beat_phase) lands on anchor+k*grid_s.

    The wait is recomputed from the measured time at every switch, so the grid never drifts even
    if a segment ran slightly long; the only cost is a fraction of a beat of extra standing.
    """
    if grid_s<=0.:
        return 0.
    target=now+float(first_beat_phase)
    steps=int(np.ceil((target-anchor)/grid_s))
    return float(max(0.,anchor+steps*grid_s-target))


def parse_beat_phases(spec,count,measure):
    """Per-segment first-beat phases from `--segment-beat-phase`.

    Entries may be seconds, empty (or `auto`) to measure the clip, or omitted for later segments.
    """
    tokens=[token.strip() for token in str(spec or '').split(',')]
    phases=[]
    for index in range(count):
        token=tokens[index] if index<len(tokens) else ''
        if token and token.lower()!='auto':
            try:
                phases.append(float(token))
            except ValueError:
                raise ValueError(f'--segment-beat-phase entry {index+1} is not a number: {token!r}')
        else:
            phases.append(float(measure(index)))
    return phases


def run(args):
    # Runs in deploy, without importing Torch, MuJoCo or Isaac Lab.
    import csv
    import subprocess
    import threading
    paths=_segment_paths(args)
    # 预加载全部段（含 ONNX 会话创建与一次预热推理），使运行中的切换退化为变量替换。
    segments=[]; preload_ms=[]
    for path in paths:
        begin=time.perf_counter()
        segments.append(load_runtime(path))
        preload_ms.append((time.perf_counter()-begin)*1000.)
    for path,segment in zip(paths[1:],segments[1:]):
        _check_segment_contract(segments[0][0],segment[0],path)
    # 接缝前提：每段的首末帧都必须是标准站姿，否则切换时要机器人瞬间扑向半途的参考（会失稳）。
    if len(segments)>1 and not getattr(args,'segment_allow_off_stance',False):
        offenders=off_stance_segments(segments)
        if offenders:
            detail='; '.join('%d:%s(首帧 %.3f / 末帧 %.3f rad)'
                             % (item['index'],Path(item['motion']).name,item['first'],item['last'])
                             for item in offenders)
            raise SystemExit('拒绝串播：以下段的参考不在标准站姿 —— '+detail+
                             '。请单独播放这些动作，或确认后加 --segment-allow-off-stance 强制（不推荐）')
    # 相位对齐（--segment-beat > 0）：每段的「首拍」都落到 anchor+k*节拍 的等距网格上。
    # 段间多保持的那点站姿就是对齐代价；其它行为（默认关闭）与改动前逐位一致。
    beat_grid=float(getattr(args,'segment_beat',0.) or 0.)
    beat_phases=[]
    if beat_grid>0:
        try:
            beat_phases=parse_beat_phases(getattr(args,'segment_beat_phase',''),
                                          len(segments),
                                          lambda index: reference_beat_phase(segments[index][1],
                                                                            segments[index][3].sample_dt))
        except ValueError as exc:
            raise SystemExit(str(exc))
        print('[beat] 节拍网格 %.4f s；各段首拍相位(s): %s'
              % (beat_grid,', '.join('%.3f'%phase for phase in beat_phases)))
        if any(phase<=0. for phase in beat_phases):
            print('[beat] 提示：有段未检测到明确节拍（相位 0）→ 该段只按网格对齐起点，不额外等待')
    beat_anchor=None
    c,r,policy,builder=segments[0]
    if args.dry_run:
        raw=np.zeros(12,np.float32); target=np.clip(r['joint_pos'][0],c['lower'],c['upper'])
        obs=builder.build(step=0,base_quat=r['body_quat_w'][0,c['base']],omega_body=np.zeros(3),
                          q=r['joint_pos'][0],dq=r['joint_vel'][0],raw=raw,
                          **sim_state_kwargs(builder,None,None))
        action=policy.run(None,{'observation_history':obs})[0]
        if action.shape != (1,12) or not np.isfinite(action).all(): raise ValueError('Invalid policy output')
        print(json.dumps(dict(status='sdk_preflight_passed',observation_shape=list(obs.shape),
                              kp=c['kp'],kd=c['kd'],scale=c['scale'],stand_pd=[args.stand_kp,args.stand_kd],
                              domain=77,interface='lo',loop_mode=(c.get('loop') or {}).get('mode'),
                              viewing_override=c.get('viewing_override'))))
        return
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize,ChannelPublisher,ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_,LowState_
    from unitree_sdk2py.utils.crc import CRC
    simulator=None; publisher=None; command=None
    stop=threading.Event(); lock=threading.Lock(); latest=[None]; reader_errors=[]
    command_lock=threading.Lock(); publisher_thread=None; subscriber=None; reader_thread=None
    sport_thread=None; shadow_stream=None
    try:
        if not args.simulator.is_file(): raise FileNotFoundError(args.simulator)
        # Fixed local interface/domain; no CLI option can target physical hardware.
        simulator=subprocess.Popen([str(args.simulator.resolve()),'-r','go2','-n','lo','-i','77'],
                                    cwd=args.simulator.resolve().parent)
        ChannelFactoryInitialize(77,'lo')
        publisher=ChannelPublisher('rt/lowcmd',LowCmd_); publisher.Init()
        subscriber=ChannelSubscriber('rt/lowstate',LowState_); subscriber.Init()
        # Base position is only available from rt/sportmodestate, which the local simulator
        # publishes (a real robot stops publishing it once its motion service is released). The
        # shadow record therefore treats position as optional.
        sport_subscriber=None; sport=[None]; sport_vel=[None]
        try:
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
            sport_subscriber=ChannelSubscriber('rt/sportmodestate',SportModeState_); sport_subscriber.Init()
        except Exception:
            sport_subscriber=None
        def reader():
            # 仿真侧以 ~1 kHz 发布 LowState，而一条消息解算成 numpy 要几十次字段访问（~0.1 ms），
            # 读者线程做不到这个速率；追不上就只能拿到队列里靠前的旧样本，滞后随控制步累积。
            # 这里只存原始消息引用（µs 级），解算挪到 state()：控制步每步只算一次。
            try:
                while not stop.is_set():
                    msg=subscriber.Read(timeout=.1)
                    if msg is None: continue
                    with lock:
                        latest[0]=(time.monotonic(),msg)
                        read_count[0]+=1
                    # 控制周期是 33 ms，不需要按 1 kHz 追发布：反序列化一条 LowState 会吃 GIL，
                    # 跑满 1000 Hz 时控制线程会被反复抢占（实测单步被拖到 ~17 ms）。
                    # 限流到 ~200 Hz：状态最多 5 ms 旧，换取控制步不再被抢。
                    stop.wait(.005)
            except Exception as exc: reader_errors.append(str(exc))
        reader_thread=threading.Thread(target=reader,daemon=True)
        reader_thread.start()
        def sport_reader():
            while not stop.is_set():
                try:
                    msg=sport_subscriber.Read(timeout=.1) if sport_subscriber is not None else None
                except Exception:
                    return
                if msg is None: continue
                position=np.array(msg.position,float)
                velocity=getattr(msg,'velocity',None)
                velocity=None if velocity is None else np.array(velocity,float)
                with lock:
                    if np.isfinite(position).all(): sport[0]=position
                    if velocity is not None and np.isfinite(velocity).all(): sport_vel[0]=velocity
        sport_thread=None
        if sport_subscriber is not None:
            sport_thread=threading.Thread(target=sport_reader,daemon=True)
            sport_thread.start()
        deadline=time.monotonic()+30
        while latest[0] is None:
            if simulator.poll() is not None or reader_errors or time.monotonic()>deadline:
                raise RuntimeError('No valid local simulator state: '+str(reader_errors))
            time.sleep(.02)
        command=unitree_go_msg_dds__LowCmd_(); command.head[0]=0xFE; command.head[1]=0xEF; command.level_flag=0xFF
        for motor in command.motor_cmd:
            motor.mode=1; motor.q=2.146e9; motor.dq=16000.; motor.kp=0.; motor.kd=0.; motor.tau=0.
        crc=CRC(); sdk_from_policy,policy_from_sdk=joint_maps(c['names'])
        def state():
            with lock: s=latest[0]
            if simulator.poll() is not None: raise RuntimeError('Simulator closed')
            if time.monotonic()-s[0]>.1: raise RuntimeError('DDS state stale; stopping command stream')
            return s
        def send(target,kp,kd):
            from sim2real.policy.gains import gain_vector
            kp, kd = gain_vector(kp)[sdk_from_policy], gain_vector(kd)[sdk_from_policy]
            with command_lock:
                for i,value in enumerate(target[sdk_from_policy]):
                    m=command.motor_cmd[i]; m.q=float(value); m.dq=0.; m.kp=float(kp[i]); m.kd=float(kd[i]); m.tau=0.
        def publish():
            try:
                while not stop.is_set():
                    state()  # Never keep streaming an active target on stale feedback.
                    with command_lock:
                        command.crc=crc.Crc(command)
                        accepted=publisher.Write(command)
                    if accepted is False:
                        raise RuntimeError('DDS rejected command write; stopping command stream')
                    stop.wait(.004)
            except Exception as exc:
                reader_errors.append(str(exc)); stop.set()
        initial=state()[1][policy_from_sdk]
        # 站立相位固定把机器人摆到仓库标准站立（任何动作都从同一个站姿起步）；--stand-pose clip
        # 保留旧行为（摆到该动作首帧），便于对照。
        # STAND_JOINTS is written in SDK motor order; send() consumes policy order, so map it.
        # Skipping the map silently scripts a wrong stand pose for any package whose policy order
        # is not the SDK order (external 165-D packages): measured 0.09-0.52 rad instead of 0.02.
        stance=np.clip(np.array([STAND_JOINTS[SDK_NAMES.index(n)] for n in c['names']],float),
                       c['lower'],c['upper'])
        target=stance if args.stand_pose=='standard' else np.clip(np.asarray(r['joint_pos'][0],float),c['lower'],c['upper'])
        deviation=stance_deviation(r['joint_pos'][0],c['names'])
        print(f'[interface] stand PD={args.stand_kp}/{args.stand_kd}; RL PD={c["kp"]}/{c["kd"]}; scale={c["scale"]}; '
              f'stand {args.stand_time}s + hold {args.stand_hold}s; residual ramp={args.rl_ramp}s')
        print(f'[interface] stand pose={args.stand_pose} (canonical stance hip 0 / thigh 0.78 / calf -1.43); '
              f'clip frame 0 is {deviation:.3f} rad away from it')
        if c.get('viewing_override'):
            print('[interface] viewing override '+json.dumps(c['viewing_override']['changes'])+
                  ' (display only; the trained policy contract is unchanged)')
        send(initial,args.stand_kp,args.stand_kd)
        publisher_thread=threading.Thread(target=publish,daemon=True)
        publisher_thread.start()
        begin=time.monotonic()
        while time.monotonic()-begin<args.stand_time:
            if stop.is_set(): raise RuntimeError(str(reader_errors))
            state(); alpha=min(1.,(time.monotonic()-begin)/args.stand_time)
            alpha=alpha*alpha*(3.-2.*alpha)
            send((1-alpha)*initial+alpha*target,args.stand_kp,args.stand_kd); time.sleep(c['dt'])
        # 站姿保持：插值到位后再稳住一段时间，抹掉 PD 下垂与插值残余，交接点才干净。
        if args.stand_hold>0:
            hold_begin=time.monotonic()
            while time.monotonic()-hold_begin<args.stand_hold:
                if stop.is_set(): raise RuntimeError(str(reader_errors))
                state(); send(target,args.stand_kp,args.stand_kd); time.sleep(c['dt'])
        path=args.runtime.parent/'sdk_metrics.csv'
        shadow_path=args.runtime.parent/'shadow_state.json'
        shadow_csv=args.runtime.parent/'shadow_states.csv'
        switch_csv=args.runtime.parent/'switch_latency.csv'
        shadow_header=['wall_time_s','segment','step','frame','align_yaw_rad','px','py','pz','qw','qx','qy','qz',
                       *[f'q_{name}' for name in c['names']]]
        if args.shadow_state and shadow_csv.exists(): raise FileExistsError(shadow_csv)
        if path.exists(): raise FileExistsError(path)
        if len(segments)>1 and switch_csv.exists(): raise FileExistsError(switch_csv)
        shadow_stream=shadow_csv.open('w',newline='') if args.shadow_state else None
        if len(segments)>1:
            print('[sequence] %d 段（全部已预加载并预热，运行中切换=变量替换）: ' % len(segments)
                  +' -> '.join(Path(str(segment[0]['motion'])).name for segment in segments))
            print('[sequence] 预加载耗时: '+', '.join('%s=%.1fms'%(Path(str(segments[i][0]['motion'])).name,preload_ms[i])
                                                       for i in range(len(segments))))
            print('[sequence] 段长=%s；段间 hold=%.3fs ramp=%.3fs tol=%.3frad settle_rms=%.3frad'
                  % (('%.3fs'%args.segment_seconds) if args.segment_seconds>0 else ('%s 周期'%args.segment_cycles),
                     args.segment_hold,args.segment_ramp,args.segment_tolerance,args.segment_settle_rms))
        with path.open('w',newline='') as stream:
            writer=csv.writer(stream); writer.writerow([
                'wall_time_s','segment','frame','joint_rms_rad','state_age_s','overrun_s',
                *[f'obs_{i}' for i in range(policy.get_inputs()[0].shape[1])],
                *[f'{field}_{name}' for field in ('action','ref_q','target_q','measured_q','measured_dq') for name in c['names']]])
            shadow_writer=None
            if shadow_stream is not None:
                shadow_writer=csv.writer(shadow_stream); shadow_writer.writerow(shadow_header)
            switch_stream=switch_csv.open('w',newline='') if len(segments)>1 else None
            switch_writer=None
            if switch_stream is not None:
                switch_writer=csv.writer(switch_stream)
                switch_writer.writerow(['switch_no','from_segment','to_segment','command_gap_s','settle_time_s',
                                        'steps_to_settle','preload_ms','stance_deviation_rad','ramp_used_s',
                                        'align_yaw_rad','rms_first','rms_settled','beat_wait_s'])
            run_start=time.monotonic(); last_command_at=None; switches=[]
            flush_interval=.5; next_flush=run_start+flush_interval; last_shadow=0.
            # 逐步耗时拆解：[读状态, 装配obs, ONNX推理, 下发]，用于区分"观测滞后"与"本步计算"。
            timing=[0.,0.,0.,0.,0.]; timing_steps=0
            for index,(ci,ri,pi,bi) in enumerate(segments):
                velocity_mode=bool(ci.get('velocity_mode'))
                switch_begin=time.monotonic(); ramp_used=0.; gap=None; deviation=0.; beat_wait=0.
                if index==0 and beat_grid>0:
                    # 第一段的首拍定义网格原点；之后每段都按实测时间重新对齐，误差不累积。
                    beat_anchor=time.monotonic()+beat_phases[0]
                if index>0:
                    # 接缝：每段的参考首帧都是仓库标准站立（已逐位实测为 0.00000 rad），
                    # 所以默认 hold=0 即可无缝；只有实测偏离超过容差时才先插值回站姿。
                    current=np.asarray(state()[1][policy_from_sdk],float)
                    deviation=float(np.max(np.abs(current-np.asarray(stance,float))))
                    if deviation>args.segment_tolerance and args.segment_ramp>0:
                        ramp_used=args.segment_ramp; begin=time.monotonic()
                        while time.monotonic()-begin<ramp_used:
                            if stop.is_set(): raise RuntimeError(str(reader_errors))
                            a=min(1.,(time.monotonic()-begin)/ramp_used); a=a*a*(3.-2.*a)
                            state(); send((1-a)*current+a*np.asarray(stance,float),args.stand_kp,args.stand_kd)
                            time.sleep(ci['dt'])
                    if args.segment_hold>0:
                        begin=time.monotonic()
                        while time.monotonic()-begin<args.segment_hold:
                            if stop.is_set(): raise RuntimeError(str(reader_errors))
                            state(); send(stance,args.stand_kp,args.stand_kd); time.sleep(ci['dt'])
                    if beat_grid>0:
                        # 只多保持一小段站姿（≤1 拍），把本段首拍推到网格上：位姿连续、节拍等距。
                        beat_wait=beat_wait_s(time.monotonic(),beat_phases[index],beat_grid,beat_anchor)
                        if beat_wait>0:
                            begin=time.monotonic()
                            while time.monotonic()-begin<beat_wait:
                                if stop.is_set(): raise RuntimeError(str(reader_errors))
                                state(); send(stance,args.stand_kp,args.stand_kd); time.sleep(ci['dt'])
                        print('[beat] 接缝 %d→%d：额外保持站姿 %.3f s，使首拍落在 %.4f s 网格上'
                              % (index-1,index,beat_wait,beat_grid))
                    send(stance,args.stand_kp,args.stand_kd)
                # Align only heading, preserving reference tilt and all relative motion.
                align_yaw=align_reference_heading(ri,ci['base'],state()[3])
                bi.reset(); raw=np.zeros(12,np.float32); step=0; tick=time.monotonic()
                # 单段（未给 --sequence）保持原有 --duration 语义，行为与改动前一致；
                # 多段时每段长度由 --segment-seconds / --segment-cycles 决定。
                total=(_segment_steps(args,ci,ri,index) if len(segments)>1
                       else max(1,int(round(args.duration/ci['dt']))))
                record=None; settled=False
                while step<total:
                    if stop.is_set(): raise RuntimeError(str(reader_errors))
                    stamp,q,dq,quat,gyro=state(); q=q[policy_from_sdk]; dq=dq[policy_from_sdk]
                    obs=bi.build(step=step,base_quat=quat,omega_body=gyro,q=q,dq=dq,raw=raw)
                    # 残差斜坡：交接后的前 rl_ramp 秒里把策略输出逐步加载到 100%，
                    # 并把**实际发出**的值写回 action 历史（与训练时"命令=物理输入"一致）。
                    alpha=residual_ramp(step,ci['dt'],args.rl_ramp)
                    raw=(pi.run(None,{'observation_history':obs})[0][0]*alpha).astype(np.float32)
                    reference_q=bi.target_reference(step)
                    frame=int(bi.times(step,[1])[0]/bi.sample_dt)%len(ri['joint_pos'])
                    target=joint_target(reference_q,raw,ci)
                    send(target,ci['kp'],ci['kd']); tick+=ci['dt']
                    now=time.monotonic(); rms=float(np.sqrt(np.mean((q-reference_q)**2)))
                    if step==0:
                        gap=float('nan') if last_command_at is None else now-last_command_at
                        record=dict(switch_no=index,from_segment=index-1,to_segment=index,
                                    command_gap_s=gap,settle_time_s=float('nan'),steps_to_settle=-1,
                                    preload_ms=preload_ms[index],stance_deviation_rad=deviation,
                                    ramp_used_s=ramp_used,align_yaw_rad=float(align_yaw),
                                    rms_first=rms,rms_settled=float('nan'),beat_wait_s=beat_wait)
                    if not settled and rms<=args.segment_settle_rms:
                        settled=True
                        if record is not None:
                            record['settle_time_s']=now-switch_begin; record['steps_to_settle']=step
                            record['rms_settled']=rms
                            if switch_writer is not None and index>0:
                                switch_writer.writerow([record[k] for k in ('switch_no','from_segment','to_segment',
                                    'command_gap_s','settle_time_s','steps_to_settle','preload_ms',
                                    'stance_deviation_rad','ramp_used_s','align_yaw_rad','rms_first','rms_settled',
                                    'beat_wait_s')])
                                switch_stream.flush()
                    writer.writerow([now-run_start,index,frame,rms,now-stamp,max(0.,now-tick),
                                     *obs[0],*raw,*reference_q,*target,*q,*dq])
                    # 落盘移出控制步的临界路径：行先攒在缓冲区，每 flush_interval 秒落一次盘。
                    if now>=next_flush:
                        stream.flush()
                        if shadow_stream is not None: shadow_stream.flush()
                        next_flush=now+flush_interval
                    if args.shadow_state:
                        with lock: position=sport[0]
                        # 影子 CSV 每步都记（缓冲），JSON 只按 ~20 Hz 写，避免每步一次文件写。
                        shadow_writer.writerow([now-run_start,index,step,frame,float(align_yaw),
                            *([float('nan')]*3 if position is None else [float(v) for v in np.asarray(position,float)]),
                            *[float(v) for v in quat],*[float(v) for v in q]])
                        if now-last_shadow>=.05:
                            last_shadow=now
                            write_shadow_state(shadow_path,t=now-run_start,frame=frame,step=step,
                                               align_yaw_rad=float(align_yaw),joint_names=list(ci['names']),
                                               q=q.tolist(),dq=dq.tolist(),quat=quat.tolist(),gyro=gyro.tolist(),
                                               position=None if position is None else np.asarray(position,float).tolist())
                    last_command_at=now; step+=1
                    time.sleep(max(0.,tick-time.monotonic()))
                if index>0 and record is not None:
                    switches.append(record)
                    if switch_writer is not None and not settled:
                        switch_writer.writerow([record[k] for k in ('switch_no','from_segment','to_segment',
                            'command_gap_s','settle_time_s','steps_to_settle','preload_ms',
                            'stance_deviation_rad','ramp_used_s','align_yaw_rad','rms_first','rms_settled',
                            'beat_wait_s')])
                        switch_stream.flush()
        if switch_stream is not None: switch_stream.close()
        print('SDK validation finished: '+str(path))
        if switches:
            def stats(key):
                values=[s[key] for s in switches if np.isfinite(s[key])]
                return (float(np.min(values)),float(np.mean(values)),float(np.max(values))) if values else None
            for key,label in (('command_gap_s','段间指令间隔（切换延迟）'),('settle_time_s','新段到位时间'),
                              ('beat_wait_s','段间相位对齐等待（保持站姿）')):
                value=stats(key)
                if value is None: print(f'[switch] {label}: 无满足条件的样本'); continue
                print(f'[switch] {label}: 最小 {value[0]*1000:.1f} ms / 平均 {value[1]*1000:.1f} ms / 最大 {value[2]*1000:.1f} ms'
                      f'（{len(switches)} 次切换）')
            print('[switch] 预加载（开跑前，不计入切换延迟）: '
                  +', '.join('%.1fms'%ms for ms in preload_ms))
            print('[switch] 明细: '+str(switch_csv))
    finally:
        stop.set()
        if scope is not None: scope.close()
        if shadow_stream is not None: shadow_stream.close()
        if publisher_thread is not None: publisher_thread.join(timeout=1)
        if reader_thread is not None: reader_thread.join(timeout=1)
        if sport_thread is not None: sport_thread.join(timeout=1)
        if publisher is not None and command is not None:
            for m in command.motor_cmd: m.kp=0.; m.kd=0.; m.tau=0.
            try:
                command.crc=CRC().Crc(command); publisher.Write(command)
            except Exception: pass
        if simulator is not None and simulator.poll() is None:
            simulator.terminate()
            try: simulator.wait(timeout=5)
            except subprocess.TimeoutExpired: simulator.kill(); simulator.wait()


def reference_yaw_offset(reference, base, measured_quat):
    """Yaw (world z) that turns the reference's initial heading into the measured one."""
    from rl_infra.artifacts.kinematics import quaternion_matrix
    measured=quaternion_matrix(measured_quat)
    initial=quaternion_matrix(reference['body_quat_w'][0,base])
    return np.arctan2(measured[1,0],measured[0,0])-np.arctan2(initial[1,0],initial[0,0])


def rotate_reference_by_yaw(reference, yaw):
    """Rotate every world-frame reference quantity about world z.

    Rotating orientations alone would leave body-frame reference velocity turned by -yaw, so the
    Actor would see a heading-dependent reference, and would break the reference's own consistency
    because body_lin_vel_w is the derivative of body_pos_w and body_ang_vel_w the angular velocity
    of body_quat_w.
    """
    co,si=np.cos(yaw),np.sin(yaw)
    rotation=np.array([[co,-si,0.],[si,co,0.],[0.,0.,1.]])
    for name in ('body_pos_w','body_lin_vel_w','body_ang_vel_w'):
        value=reference.get(name)
        if value is not None:
            value[...] = value@rotation.T
    hc,hs=np.cos(yaw/2),np.sin(yaw/2)
    q=reference['body_quat_w'].copy()
    reference['body_quat_w'][...,0]=hc*q[...,0]-hs*q[...,3]
    reference['body_quat_w'][...,1]=hc*q[...,1]-hs*q[...,2]
    reference['body_quat_w'][...,2]=hc*q[...,2]+hs*q[...,1]
    reference['body_quat_w'][...,3]=hc*q[...,3]+hs*q[...,0]


def align_reference_heading(reference, base, measured_quat):
    """Rotate the whole reference by the initial yaw offset; returns the applied yaw."""
    yaw=reference_yaw_offset(reference,base,measured_quat)
    rotate_reference_by_yaw(reference,yaw)
    return float(yaw)


def add_run_arguments(parser):
    parser.add_argument('runtime',type=Path); parser.add_argument('--simulator',type=Path,required=True)
    # 8 s matches the physical commissioning ramp to the reference first frame.
    # 2 s 的趴→站插值 + 1 s 站姿保持（真机调试入口 onnx_real 仍用 8 s，那是实机安全时序，不随此处变化）。
    parser.add_argument('--duration',type=float,default=30.); parser.add_argument('--stand-time',type=float,default=2.)
    parser.add_argument('--stand-hold',type=float,default=1.,
                        help='插值到站姿后再保持该秒数，抵消 PD 下垂与插值残余（0 关闭）')
    # Standing uses the physical controller's PD; only the RL phase uses c['kp']/c['kd'].
    parser.add_argument('--stand-kp',type=float,default=STAND_PD[0]); parser.add_argument('--stand-kd',type=float,default=STAND_PD[1])
    parser.add_argument('--rl-ramp',type=float,default=0.5,
                        help='站立→RL 交接后把残差从 0 斜坡加载到 100%% 的秒数（默认 0.5，0 关闭）')
    parser.add_argument('--stand-pose',choices=('standard','clip'),default='standard',
                        help='站立相位目标：standard=仓库标准站立（默认，任何动作都从它起步）；'
                             'clip=该动作首帧（旧行为，便于对照）')
    parser.add_argument('--dry-run',action='store_true')
    # Writes <run dir>/shadow_state.json during the RL phase so sim2real.cli.shadow_view can draw
    # the policy robot next to the reference ghost in one window. Best effort: without
    # rt/sportmodestate the record simply has no base position.
    parser.add_argument('--shadow-state',action='store_true',
                        help='Record per-tick policy state for the reference-ghost viewer')
    # 段序列（多模型无缝拼接）：位置参数是第一段，--sequence 里的每个 runtime.json 依次接在后面。
    # 每个段自带 policy.onnx / runtime_reference.npz / kp,kd,scale，且各自的归一化已烘焙进 ONNX。
    parser.add_argument('--sequence',default='',
                        help='后续段的 runtime.json，逗号分隔（每个在自己的目录里）；给出后按顺序无缝执行，'
                             '段间不阻尼、不重启仿真、不重做站姿')
    parser.add_argument('--segment-cycles',type=str,default='1',
                        help='每段执行的参考周期数（默认 1，接缝落在闭环点）；可用逗号给出按段列表'
                             '（如 8,4,4,1），把重复段并成一段连续运行，不足的段沿用最后一个值')
    parser.add_argument('--segment-seconds',type=float,default=0.,
                        help='每段执行秒数；>0 时覆盖 --segment-cycles')
    parser.add_argument('--segment-hold',type=float,default=0.,
                        help='段间在标准站立保持的秒数；0（默认）= 最短切换延迟'
                             '（各段首末帧都精确等于标准站立，位姿本连续）')
    parser.add_argument('--segment-ramp',type=float,default=1.,
                        help='段间实测姿态偏差超过 --segment-tolerance 时，插值回站姿的秒数（默认 1.0）')
    parser.add_argument('--segment-tolerance',type=float,default=0.35,
                        help='段间允许的姿态偏差（rad，默认 0.35）')
    parser.add_argument('--segment-settle-rms',type=float,default=0.15,
                        help='判定「新段已跟上」的 joint_rms 阈值（rad，默认 0.15），用于统计到位时间')
    # 相位对齐：接缝处只多保持一小段站姿，把每段的「首拍」推到等距网格上，避免抢拍/拖拍。
    # 位姿仍从标准站立起步（各段首末帧都等于站姿），所以这不会破坏接缝的姿态连续性。
    parser.add_argument('--segment-beat',type=float,default=0.,
                        help='段间节拍网格（秒，如 0.495 = 4 拍族的拍长）；>0 时启用相位对齐，0（默认）关闭')
    parser.add_argument('--segment-beat-phase',default='',
                        help='各段首拍相位（秒，逗号分隔，可少于段数）；留空或写 auto = 从参考轨迹自动检测')
    parser.add_argument('--segment-allow-off-stance',action='store_true',
                        help='强制串播「首帧或末帧不在标准站姿」的段（默认拒绝，因为切换时机器人要瞬间扑向半途参考）')


def validate_run_arguments(args,parser):
    limits=np.array([args.duration,args.stand_time,args.stand_kp,args.stand_kd])
    if not np.isfinite(limits).all() or (limits<=0).any():
        parser.error('duration, stand-time, stand-kp and stand-kd must be positive')
    if not np.isfinite(args.stand_hold) or args.stand_hold<0:
        parser.error('stand-hold must be finite and non-negative')
    segment_limits=np.array([args.segment_hold,args.segment_ramp,args.segment_tolerance,args.segment_settle_rms,
                             getattr(args,'segment_beat',0.)])
    if not np.isfinite(segment_limits).all() or (segment_limits<0).any():
        parser.error('segment-hold/ramp/tolerance/settle-rms/beat must be finite and non-negative')
    try:
        segment_cycle_counts(args.segment_cycles)
    except ValueError as exc:
        parser.error(str(exc))
    # 段可以是已 prepared 的 runtime.json，也可以是 ONNX 导出目录（内部自动准备到临时目录）。
    for entry in str(args.sequence).split(','):
        entry=entry.strip()
        if entry and not (Path(entry).is_file() or Path(entry).is_dir()):
            parser.error('sequence entry not found: '+entry)


def run_parser(argv=None):
    parser=argparse.ArgumentParser(prog='sdk_validate run',description=__doc__)
    add_run_arguments(parser)
    args=parser.parse_args(argv); validate_run_arguments(args,parser)
    return args


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('prepare'); a.add_argument('model',type=Path); a.add_argument('--project-root',type=Path,required=True); a.add_argument('--output',type=Path,required=True)
    a.add_argument('--loop-mode',choices=('manifest','none','repeat'),
                   help='Display-only override of the loop the viewer replays')
    a.add_argument('--loop-stationary-s',type=float,
                   help='Display-only override of the dwell between cycles, seconds')
    add_run_arguments(sub.add_parser('run'))
    args=p.parse_args()
    if args.mode=='prepare': prepare(args)
    else:
        validate_run_arguments(args,p)
        run(args)


if __name__=='__main__': main()
