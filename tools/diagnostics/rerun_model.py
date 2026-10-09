"""Prepare exact URDF visual meshes locally, then attach them to a live recording."""
import argparse
import json
from pathlib import Path
import uuid
import xml.etree.ElementTree as ET


def prepare(asset_root, output):
    import numpy as np
    import trimesh
    from rl_infra.artifacts.kinematics import origin
    manifest = json.loads((asset_root/'asset_manifest.json').read_text())
    root = ET.parse(asset_root/manifest['entrypoint']).getroot()
    output.mkdir(parents=True, exist_ok=False)
    visuals = []
    for link in root.findall('link'):
        for index, visual in enumerate(link.findall('visual')):
            mesh = visual.find('geometry/mesh')
            if mesh is None:
                raise ValueError('Expected mesh visual: '+link.get('name'))
            prefix = 'package://'+manifest['package_name']+'/'
            filename = mesh.get('filename')
            if not filename.startswith(prefix):
                raise ValueError('Unexpected mesh path: '+filename)
            source = (asset_root/filename[len(prefix):]).resolve()
            source.relative_to(asset_root.resolve())
            scene = trimesh.load(source,force='scene')
            xyz, rotation = origin(visual)
            transform = np.eye(4)
            transform[:3,:3] = rotation@np.diag(np.fromstring(mesh.get('scale','1 1 1'),sep=' '))
            transform[:3,3] = xyz
            scene.apply_transform(transform)
            name = f'{link.get("name")}-{index}.glb'
            scene.export(output/name)
            visuals.append({'link':link.get('name'),'file':name,
                            'geometries':len(scene.geometry)})
    (output/'visuals.json').write_text(json.dumps(visuals,indent=2)+'\n')
    print(f'Prepared {len(visuals)} link visuals at {output}',flush=True)


def publish(folder, url, recording, *, output=None):
    import rerun as rr
    import rerun.blueprint as rrb
    rr.init('rl_infra_live_training',recording_id=uuid.uuid5(uuid.NAMESPACE_URL,recording))
    if output is None:
        rr.connect_tcp(url)
    else:
        # A local static recording merges with the matching remote recording ID.
        # Geometry never traverses SSH or the remote receiver in this mode.
        rr.save(str(output))
    rr.log('/',rr.ViewCoordinates.RIGHT_HAND_Z_UP,static=True)
    for visual in json.loads((folder/'visuals.json').read_text()):
        rr.log('env_0/model/'+visual['link']+'/visual',
               rr.Asset3D(path=folder/visual['file']),static=True)
    grid = []
    for i in range(-10,11):
        v = i*.2
        grid.extend([[[-2,v,0],[2,v,0]],[[v,-2,0],[v,2,0]]])
    rr.log('ground',rr.LineStrips3D(grid,colors=[110,115,125],radii=.001),static=True)
    rr.send_blueprint(rrb.Blueprint(rrb.Spatial3DView(
        name='Go2 · '+recording,origin='/',contents=['/env_0/model/**','/ground']),
        collapse_panels=False))
    rr.get_global_data_recording().flush()
    print(('Saved local model recording: '+str(output)) if output is not None else
          'Published model geometry and materials; live transforms come from training.',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','publish','save'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('--asset-root',type=Path,default=Path('assets/robots/go2/isaaclab'))
    parser.add_argument('--url',default='127.0.0.1:19876')
    parser.add_argument('--recording',required=False)
    parser.add_argument('--output',type=Path,help='Local .rrd output for save mode; no network connection')
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.asset_root,args.folder)
    else:
        if not args.recording:
            parser.error('--recording is required to attach to the training stream')
        if args.mode == 'save' and args.output is None:
            parser.error('--output is required in save mode')
        publish(args.folder,args.url,args.recording,output=args.output if args.mode == 'save' else None)


if __name__ == '__main__':
    main()
