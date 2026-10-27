"""Record the native policy validation clock at 30 fps using offscreen MuJoCo."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--duration',type=float,required=True)
    args=parser.parse_args()
    import mujoco
    import imageio_ffmpeg
    from rl_infra.validation.evaluation import mujoco as validation
    args.output.mkdir(parents=True,exist_ok=False)
    # Native validator expects to create its output directory itself.
    args.output.rmdir()
    renderer=camera=encoder=None;frames=0;next_frame=0.
    def capture(model,data,base_id,clock):
        nonlocal renderer,camera,encoder,frames,next_frame
        if renderer is None:
            model.vis.global_.offwidth=max(model.vis.global_.offwidth,1280)
            model.vis.global_.offheight=max(model.vis.global_.offheight,720)
            renderer=mujoco.Renderer(model,width=1280,height=720)
            camera=mujoco.MjvCamera();camera.distance=2.2;camera.azimuth=135;camera.elevation=-22
            encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','30','-i','pipe:0','-an','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(args.output/'sim2sim.mp4')],stdin=subprocess.PIPE)
        if clock+1e-8>=next_frame:
            camera.lookat[:]=data.xpos[base_id]
            renderer.update_scene(data,camera=camera)
            encoder.stdin.write(renderer.render().tobytes());frames+=1;next_frame+=1/30
    options=argparse.Namespace(project_root=args.root,model=args.model,output=args.output,duration=args.duration,
        headless=True,video=False,dynamics_model='native',show_reference=True,loop_mode=None,loop_stationary_s=None,start_frame=0,speed=1.)
    # Capture only after the policy tick's FK and named reference-ghost pose have
    # both been updated. Sampling inside mj_step records an intermediate ghost.
    try:code=validation.run(options,frame_callback=capture)
    finally:
        if encoder:
            encoder.stdin.close();exit_code=encoder.wait(timeout=60)
            if exit_code:raise RuntimeError('Video encoder failed')
        if renderer:renderer.close()
    if frames==0:raise RuntimeError('Validation produced no frames')
    # Decode the whole file, not merely its container header.
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(args.output/'sim2sim.mp4'),'-f','null','-'],check=True,timeout=120)
    path=args.output/'result.json';report=json.loads(path.read_text())
    report['video']={'file':'sim2sim.mp4','frames':frames,'fps':30,'duration_s':frames/30,'decode_verified':True}
    report['video']['clock_error_s']=abs(frames/30-report['simulated_s'])
    if report['video']['clock_error_s']>1/30+report['control_dt']:
        raise RuntimeError('Video duration differs from simulation clock')
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return code


if __name__=='__main__':
    raise SystemExit(main())
