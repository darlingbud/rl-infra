"""Check deployed interpreters without starting Isaac Sim or a training job."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

TRAIN_PROBE = r'''
import importlib.metadata as metadata,json,sys
from pathlib import Path
import torch,onnx,hydra,isaaclab,isaaclab_rl
from rl_infra.learning.algorithm.rsl import load_rsl
root,output=map(Path,sys.argv[1:])
assert torch.cuda.is_available(), 'Training CUDA unavailable'
fork=load_rsl(root/'third_party/rsl_rl')
torch.manual_seed(42)
model=torch.nn.Linear(2,2).eval();sample=torch.tensor([[1.,2.]])
torch.jit.trace(model,sample).save(str(output/'probe.pt'))
torch.onnx.export(model,sample,str(output/'probe.onnx'),input_names=['input'],output_names=['output'],opset_version=17,dynamo=False)
(output/'expected.json').write_text(json.dumps(model(sample).detach().numpy().tolist()))
versions={name:metadata.version(name) for name in ('torch','numpy','onnx','hydra-core','omegaconf','tensorboard','isaaclab','isaaclab_rl')}
print(json.dumps({'python':sys.executable,'versions':versions,'cuda_available':True,'torch_cuda':torch.version.cuda,'rsl':fork,'onnx_export':'passed'}))
'''

RUNTIME_PROBE = r'''
import importlib.metadata as metadata,importlib.util,json,os,site,subprocess,sys
from pathlib import Path
import numpy as np,onnxruntime as ort,mujoco,imageio_ffmpeg
root,output=map(Path,sys.argv[1:])
assert sys.prefix!=sys.base_prefix and not site.ENABLE_USER_SITE
assert importlib.util.find_spec('torch') is None, 'Runtime unexpectedly inherits training packages'
options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
session=ort.InferenceSession(str(output/'probe.onnx'),options,providers=['CPUExecutionProvider'])
actual=session.run(None,{'input':np.asarray([[1.,2.]],np.float32)})[0]
expected=np.asarray(json.loads((output/'expected.json').read_text()))
np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="2 2 .1"/><body pos="0 0 .2"><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
data=mujoco.MjData(model);mujoco.mj_forward(model,data)
renderer=mujoco.Renderer(model,width=128,height=96)
try:
 renderer.update_scene(data);frame=renderer.render();assert frame.shape==(96,128,3) and np.isfinite(frame).all()
finally:renderer.close()
ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();video=output/'environment-probe.mp4'
subprocess.run([ffmpeg,'-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','128x96','-r','10','-i','pipe:0','-an','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(video)],input=frame.tobytes()*3,check=True,timeout=30)
assert video.stat().st_size>0
subprocess.run([ffmpeg,'-v','error','-i',str(video),'-f','null','-'],check=True,timeout=30)
versions={name:metadata.version(name) for name in ('numpy','hydra-core','omegaconf','onnx','onnxruntime','mujoco','imageio-ffmpeg','pillow')}
print(json.dumps({'python':sys.executable,'isolated':True,'versions':versions,'onnx_parity':'passed','egl_render':'passed','h264_encode_decode':'passed','ffmpeg':ffmpeg}))
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--train-python',type=Path,required=True)
    parser.add_argument('--runtime-python',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--app-root',type=Path,help='Deployed training-console directory when tools are stored separately')
    args=parser.parse_args();root=args.root.resolve();output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    app=args.app_root.resolve() if args.app_root else Path(__file__).resolve().parents[1]
    env={**os.environ,'PYTHONPATH':str(root)+os.pathsep+str(app/'server/src'),'MUJOCO_GL':'egl',
         'PYOPENGL_PLATFORM':'egl','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    report={}
    for name,interpreter,code in [('training',args.train_python,TRAIN_PROBE),('runtime',args.runtime_python,RUNTIME_PROBE)]:
        result=subprocess.run([str(interpreter),'-c',code,str(root),str(output)],cwd=root,env=env,capture_output=True,text=True,timeout=120)
        (output/(name+'.log')).write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(name+' failed: '+result.stderr[-3000:])
        report[name]=json.loads(result.stdout.splitlines()[-1])
        print(name.upper(),'passed',flush=True)
    work=output/'motion-check';bundle=work/'bundle';bundle.mkdir(parents=True)
    for name in ('motion_manifest.json','motion.npz'):
        shutil.copy2(root/'assets/motions/step/go2_step_yaw_p010'/name,bundle/name)
    command=[str(args.runtime_python),'-m','training_console.adapters.prepare_input','--root',str(root),'--work',str(work),'--format','rl_infra_motion_bundle_zip_v1']
    result=subprocess.run(command,cwd=root,env=env,capture_output=True,text=True,timeout=120)
    (output/'conversion.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Conversion failed: '+result.stderr[-3000:])
    preview=json.loads((work/'preview.json').read_text());assert preview['summary']['iterations']==7000
    report['conversion']={'status':'passed','config_hash':preview['config_hash'],'episode_length_s':preview['resolved_config']['task']['episode_length_s']}
    raw_work=output/'keyframe-check';raw_work.mkdir()
    build="""import numpy as np,sys
with np.load(sys.argv[1],allow_pickle=False) as a:
 base=a['body_names'].tolist().index('base')
 qpos=np.concatenate([a['body_pos_w'][:,base],a['body_quat_w'][:,base],a['joint_pos']],axis=1)
 np.savez_compressed(sys.argv[2],qpos=qpos,time=a['timestamps'],dof_names=a['joint_names'])
"""
    subprocess.run([str(args.runtime_python),'-c',build,str(bundle/'motion.npz'),str(raw_work/'source.npz')],env=env,check=True,timeout=30)
    result=subprocess.run([str(args.runtime_python),'-m','training_console.adapters.prepare_input','--root',str(root),'--work',str(raw_work),'--format','keyframe_studio_npz_v1'],cwd=root,env=env,capture_output=True,text=True,timeout=120)
    (output/'keyframe-conversion.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Keyframe conversion failed: '+result.stderr[-3000:])
    report['keyframe_conversion']={'status':'passed','source':'constructed NPZ from tracked trajectory; not an upstream real export'}
    freeze=subprocess.check_output([str(args.runtime_python),'-m','pip','freeze','--all'],text=True)
    (output/'runtime-freeze.txt').write_text(freeze)
    (output/'environment.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('CONVERSION passed');print('REPORT',output/'environment.json')


if __name__=='__main__':main()
