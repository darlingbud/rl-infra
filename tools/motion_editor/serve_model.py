"""Render the real Go2 model for the trajectory editor's display window.

MuJoCo loads the same MJCF the training/playback stack uses (assets/robots/go2/mujoco/model),
viser draws its visual meshes in the browser, and the editor page pushes (motion, time) here
while it plays, so the window shows the real robot instead of a curve sketch. The approach
follows the same idea as a standalone keyframe studio (MuJoCo kinematics + viser rendering).

    /home/donquiheto/miniconda3/envs/m2kdr/bin/python tools/motion_editor/serve_model.py --port 8181

Endpoints (CORS open, so the editor page on another port can call them):
    GET /state?motion=<bundle>&t=<seconds>   set the pose shown by the viewer
    GET /health                              {"ok":true,"motion":...,"frame":...}
"""
import argparse
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mujoco
import numpy as np
import viser

ROOT = Path(__file__).resolve().parents[2]
MODEL_XML = ROOT / 'assets' / 'robots' / 'go2' / 'mujoco' / 'model' / 'scene.xml'
CACHE = {}
LOCK = threading.Lock()
SHOWN = {'motion': None, 't': 0.0, 'stamp': 0.0}


def bundle_for(name):
    """Accept either a motion id (a2_rock) or a bundle name (dance_a2_rock)."""
    return name if name.startswith('dance_') else 'dance_' + name


def load_motion(bundle):
    """Cached (joint names, joint angles, base pose, fps) of one prepared motion package."""
    with LOCK:
        if bundle in CACHE:
            return CACHE[bundle]
    path = ROOT / 'assets' / 'motions' / bundle / 'motion.npz'
    if not path.is_file():
        return None
    archive = np.load(path)
    names = [str(item) for item in archive['joint_names']] if 'joint_names' in archive.files else []
    entry = dict(joint_pos=np.asarray(archive['joint_pos'], float),
                 joint_vel=np.asarray(archive['joint_vel'], float) if 'joint_vel' in archive.files else None,
                 body_pos_w=np.asarray(archive['body_pos_w'], float),
                 body_quat_w=np.asarray(archive['body_quat_w'], float),
                 body_names=[str(item) for item in archive['body_names']],
                 joint_names=names,
                 fps=float(archive['fps']) if 'fps' in archive.files else 50.0)
    with LOCK:
        CACHE[bundle] = entry
    return entry


class Viewer:
    """Viser scene holding the robot's visual meshes, updated from the motion packages."""

    def __init__(self, port, host):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
        self.data = mujoco.MjData(self.model)
        self.server = viser.ViserServer(host=host, port=port, label='Go2 轨迹展示')
        self.server.scene.add_grid('/ground', width=6.0, height=6.0, infinite_grid=True)
        self.handles = {}
        self._build_meshes()
        self.joint_map = self._joint_map()
        self.base_body = self._base_body()
        self.motion = None
        self.motion_name = None
        self.frame = -1

    def _build_meshes(self):
        for geom_id in range(self.model.ngeom):
            if self.model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh_id = self.model.geom_dataid[geom_id]
            if mesh_id < 0:
                continue
            start = self.model.mesh_vertadr[mesh_id]
            count = self.model.mesh_vertnum[mesh_id]
            vertices = np.asarray(self.model.mesh_vert[start:start + count], float)
            faces = np.asarray(self.model.mesh_face[self.model.mesh_faceadr[mesh_id]:
                                                    self.model.mesh_faceadr[mesh_id] +
                                                    self.model.mesh_facenum[mesh_id]], np.int32)
            rgba = np.asarray(self.model.geom_rgba[geom_id], float)
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or f'geom_{geom_id}'
            self.handles[geom_id] = self.server.scene.add_mesh_simple(
                f'/robot/{name}', vertices=vertices, faces=faces,
                color=tuple((rgba[:3] * 255).astype(int)), opacity=float(rgba[3]),
                flat_shading=True, position=(0.0, 0.0, 0.0), wxyz=(1.0, 0.0, 0.0, 0.0))

    def _joint_map(self):
        """Model joint order -> column index in the motion package."""
        names = self.joint_map_names = []
        mapping = {}
        for joint_id in range(self.model.njnt):
            if self.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                continue
            mapping[self.model.jnt_qposadr[joint_id]] = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        return mapping

    def _base_body(self):
        probe = load_motion('dance_a2_rock')
        if probe is None:
            return 0
        for index, name in enumerate(probe['body_names']):
            if name.lower() in ('base', 'trunk', 'body', 'floating_base'):
                return index
        return 0

    def _qpos(self, entry, frame):
        frame = int(np.clip(frame, 0, len(entry['joint_pos']) - 1))
        base = self.base_body
        qpos = np.zeros(self.model.nq)
        qpos[0:3] = entry['body_pos_w'][frame, base]
        quat = entry['body_quat_w'][frame, base]                     # wxyz, matches MuJoCo
        qpos[3:7] = quat / (np.linalg.norm(quat) or 1.0)
        columns = {name: index for index, name in enumerate(entry['joint_names'])}
        for address, joint_name in self.joint_map.items():
            column = columns.get(joint_name)
            if column is None and joint_name:
                column = columns.get(joint_name.replace('_joint', ''))
            if column is not None:
                qpos[address] = entry['joint_pos'][frame, column]
        return qpos

    def set_motion(self, bundle, t):
        entry = load_motion(bundle)
        if entry is None:
            return False
        self.motion = entry
        self.motion_name = bundle
        fps = entry['fps'] or 50.0
        self.frame = int(round(t * fps)) % max(1, len(entry['joint_pos']))
        return True

    def apply(self):
        if self.motion is None:
            return
        self.data.qpos[:] = self._qpos(self.motion, self.frame)
        mujoco.mj_forward(self.model, self.data)
        for geom_id, handle in self.handles.items():
            handle.position = self.data.geom_xpos[geom_id]
            rotation = self.data.geom_xmat[geom_id].reshape(3, 3)
            w = float(np.sqrt(max(0.0, 1.0 + rotation[0, 0] + rotation[1, 1] + rotation[2, 2])) / 2.0)
            if w < 1e-6:
                handle.wxyz = (1.0, 0.0, 0.0, 0.0)
            else:
                handle.wxyz = (w,
                               (rotation[2, 1] - rotation[1, 2]) / (4 * w),
                               (rotation[0, 2] - rotation[2, 0]) / (4 * w),
                               (rotation[1, 0] - rotation[0, 1]) / (4 * w))
        try:
            self.server.flush()
        except Exception:
            pass


VIEWER = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def _send(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_GET(self):
        from urllib.parse import parse_qs, urlparse
        query = parse_qs(urlparse(self.path).query)
        if urlparse(self.path).path == '/health':
            self._send(dict(ok=True, motion=SHOWN['motion'], frame=VIEWER.frame if VIEWER else -1))
            return
        motion = (query.get('motion') or [''])[0]
        if not motion:
            self._send(dict(ok=False, error='motion required'), 400)
            return
        try:
            t = float((query.get('t') or ['0'])[0])
        except ValueError:
            t = 0.0
        bundle = bundle_for(motion)
        ok = VIEWER.set_motion(bundle, t) if VIEWER else False
        SHOWN.update(motion=bundle, t=t, stamp=time.time())
        if not ok:
            self._send(dict(ok=False, error='motion package not found: ' + bundle), 404)
            return
        self._send(dict(ok=True, motion=bundle, frame=VIEWER.frame))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8181)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--rate', type=float, default=30.0, help='viewer update rate (Hz)')
    args = parser.parse_args()

    global VIEWER
    # 已有实例在跑就直接复用，避免端口冲突（重复调用是安全的）。
    try:
        with urllib.request.urlopen('http://%s:%d/health' % (args.host, args.port + 1), timeout=1) as response:
            if json.loads(response.read()).get('ok'):
                print('已有实例在运行：viser http://%s:%d ，状态接口 http://%s:%d'
                      % (args.host, args.port, args.host, args.port + 1))
                return 0
    except Exception:
        pass
    # 先占住状态接口端口，冲突时立刻失败，不留半个 viser。
    server = ThreadingHTTPServer((args.host, args.port + 1), Handler)
    VIEWER = Viewer(args.port, args.host)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print('viser  视图  : http://%s:%d' % (args.host, args.port))
    print('state 接口   : http://%s:%d/state?motion=a2_rock&t=0.5' % (args.host, args.port + 1))
    print('模型         : %s' % MODEL_XML.relative_to(ROOT))
    period = 1.0 / max(1.0, args.rate)
    try:
        while True:
            VIEWER.apply()
            time.sleep(period)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
