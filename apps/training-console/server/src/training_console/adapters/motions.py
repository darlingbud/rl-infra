"""Freeze upstream input, convert if necessary, then validate the training bundle."""
import ast
import base64
import binascii
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import subprocess
import os
import threading
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, ProxyHandler
from zipfile import ZipFile, BadZipFile
from uuid import uuid4

from ..preview.protocol import Problem
from ..control import identifier, require

MAX_INPUT = 256 * 1024 * 1024
MAX_INLINE_INPUT = 16 * 1024 * 1024
MAX_INLINE_BASE64 = 4 * ((MAX_INLINE_INPUT + 2) // 3)
MAX_EXPANDED = 512 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise Problem(422, 'ASSET_REDIRECT_REJECTED', 'Supply the final allowlisted asset URL')


def check_npz(path):
    """Bound NPY header shapes before NumPy allocates arrays in the converter."""
    with ZipFile(path) as archive:
        infos = archive.infolist()
        require(0 < len(infos) <= 128 and sum(i.file_size for i in infos) <= MAX_EXPANDED,
                'trajectory', 'NPZ expanded size or array count exceeds budget')
        require(len({i.filename for i in infos}) == len(infos), 'trajectory', 'Duplicate NPZ members')
        for info in infos:
            require(info.filename.endswith('.npy') and '/' not in info.filename and '\\' not in info.filename,
                    'trajectory', 'NPZ must contain only named arrays')
            with archive.open(info) as stream:
                require(stream.read(6) == b'\x93NUMPY', 'trajectory', 'Invalid NPY magic')
                version = stream.read(2)
                require(version in (b'\x01\x00', b'\x02\x00', b'\x03\x00'), 'trajectory', 'Unsupported NPY version')
                width = 2 if version[0] == 1 else 4
                length = struct.unpack('<H' if width == 2 else '<I', stream.read(width))[0]
                require(length <= 10000, 'trajectory', 'NPY header exceeds budget')
                header = ast.literal_eval(stream.read(length).decode('utf-8' if version[0] == 3 else 'latin1'))
                dtype, shape = header['descr'], header['shape']
                require(isinstance(dtype, str) and re.fullmatch(r'[<>=|]?(?:[fiu][1248]|b1|[SU]\d{1,5})', dtype) is not None,
                        'trajectory', 'Object or unsupported NPY dtype')
                require(isinstance(shape, tuple) and len(shape) <= 4 and all(type(n) is int and 0 <= n <= 10000000 for n in shape),
                        'trajectory', 'Invalid NPY shape')
                match = re.fullmatch(r'[<>=|]?([fiubSU])(\d+)', dtype)
                size = int(match[2]) * (4 if match[1] == 'U' else 1)
                expected = math.prod(shape) * size
                require(expected <= MAX_EXPANDED and 8 + width + length + expected == info.file_size,
                        'trajectory', 'NPY shape does not match its bounded data')


class MotionIntake:
    def __init__(self, directory, settings, control):
        self.directory, self.settings, self.control = Path(directory), settings, control
        self.slots = threading.BoundedSemaphore(2)

    def prepare(self, source, action, body):
        if not self.slots.acquire(blocking=False):
            raise Problem(429, 'PREVIEW_BUSY', 'Two input conversions are already in progress; retry later')
        try:
            return self._prepare(source, action, body)
        finally:
            self.slots.release()

    def _prepare(self, source, action, body):
        identifier(action, 'action_id')
        revision = identifier(body.get('trajectory_revision'), 'trajectory_revision')
        require(body.get('template_id') == 'mimic_action_delivery_v1', 'template_id', 'Unsupported template')
        trajectory = body.get('trajectory')
        require(isinstance(trajectory, dict), 'trajectory', 'Expected an upstream trajectory description')
        format = trajectory.get('format')
        require(format in ('rl_infra_motion_bundle_zip_v1', 'keyframe_studio_npz_v1'), 'trajectory.format', 'Unsupported trajectory format')
        # Presence selects inline, even for invalid/null data: never fall back to a URL.
        inline = 'data_base64' in trajectory
        if not inline:
            download_url = trajectory.get('download_url')
            require(isinstance(download_url, str), 'trajectory',
                    'Expected trajectory.data_base64 or trajectory.download_url')
            try:
                url = urlsplit(download_url)
            except ValueError as exc:
                raise Problem(422, 'ASSET_SOURCE_REJECTED', 'Invalid download URL') from exc
            if url.hostname not in self.settings.allowed_asset_hosts or url.scheme not in ('http', 'https') or url.username or url.password:
                raise Problem(422, 'ASSET_SOURCE_REJECTED', 'Asset URL must match an explicitly allowed source host')
        digest, size = trajectory.get('sha256'), trajectory.get('size_bytes')
        require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), 'trajectory.sha256', 'Expected SHA256')
        require(type(size) is int and 0 < size <= MAX_INPUT, 'trajectory.size_bytes', 'Expected input size <= 256 MiB')
        inline_bytes = None
        if inline:
            require(size <= MAX_INLINE_INPUT, 'trajectory.size_bytes', 'Inline input must be <= 16 MiB; use download_url for larger files')
            encoded = trajectory['data_base64']
            require(isinstance(encoded, str) and bool(encoded), 'trajectory.data_base64', 'Expected a non-empty standard base64 string')
            require(len(encoded) <= MAX_INLINE_BASE64, 'trajectory.data_base64', 'Encoded inline input exceeds 16 MiB decoded budget')
            try:
                inline_bytes = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise Problem(422, 'ASSET_SOURCE_REJECTED', 'Invalid base64 in trajectory.data_base64') from exc
            require(0 < len(inline_bytes) <= MAX_INLINE_INPUT, 'trajectory.data_base64', 'Inline input must be 1 byte..16 MiB')
            require(len(inline_bytes) == size, 'trajectory.size_bytes', 'Decoded size differs from size_bytes')
            require(hashlib.sha256(inline_bytes).hexdigest() == digest, 'trajectory.sha256', 'Uploaded SHA256 mismatch')
        if not self.settings.repository_root:
            raise Problem(503, 'CONVERTER_NOT_CONFIGURED', 'Configure repository_root and converter_python before accepting training inputs')
        root = Path(self.settings.repository_root).resolve()
        work = self.directory / 'inputs' / str(uuid4())
        work.mkdir(parents=True)
        source_file = work / ('source.zip' if format.endswith('zip_v1') else 'source.npz')
        keep = False
        try:
            if inline:
                source_file.write_bytes(inline_bytes)
                inline_bytes = None
            else:
                opener = build_opener(ProxyHandler({}), NoRedirect())
                with opener.open(Request(url.geturl()), timeout=30) as response, source_file.open('wb') as output:
                    actual, hasher = 0, hashlib.sha256()
                    while chunk := response.read(1024 * 1024):
                        actual += len(chunk)
                        require(actual <= size, 'trajectory.size_bytes', 'Download exceeds declared size')
                        hasher.update(chunk); output.write(chunk)
                require(actual == size and hasher.hexdigest() == digest, 'trajectory', 'Downloaded size or SHA256 mismatch')
            bundle = work / 'bundle'
            if format == 'rl_infra_motion_bundle_zip_v1':
                bundle.mkdir()
                with ZipFile(source_file) as archive:
                    infos = archive.infolist()
                    require(sum(i.file_size for i in infos) <= MAX_EXPANDED, 'trajectory', 'Bundle exceeds expanded budget')
                    seen = set()
                    for info in infos:
                        name = PurePosixPath(info.filename)
                        require(info.filename in ('motion.npz', 'motion_manifest.json', 'validation.json') and
                                len(name.parts) == 1 and info.filename not in seen and (info.external_attr >> 16) & 0o170000 != 0o120000,
                                'trajectory', 'Unexpected, duplicate or unsafe bundle member')
                        seen.add(info.filename)
                        require(info.filename == 'motion.npz' or info.file_size <= 4*1024*1024, 'trajectory', 'Manifest or report too large')
                        (bundle / info.filename).write_bytes(archive.read(info))
                require({'motion.npz', 'motion_manifest.json'} <= seen, 'trajectory', 'Bundle lacks its manifest or arrays')
                check_npz(bundle / 'motion.npz')
            else:
                check_npz(source_file)
            env = {**os.environ, 'PYTHONPATH': str(root) + os.pathsep + str(Path(__file__).resolve().parents[2]),
                   'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
            command = [self.settings.converter_python, '-m', 'training_console.adapters.prepare_input',
                       '--root', str(root), '--work', str(work), '--format', format]
            result = subprocess.run(command, env=env, cwd=root, capture_output=True, text=True, timeout=120)
            if result.returncode:
                raise Problem(422, 'TRAJECTORY_CONVERSION_FAILED', (result.stderr or result.stdout)[-2000:])
            payload = json.loads((work / 'preview.json').read_text())
            payload.update(action_id=action, trajectory_revision=revision, trajectory_sha256=digest,
                           input_id=work.name,
                           display_name=body.get('display_name', action), compatible=True,
                           conversion={'source_format': format, 'source_sha256': digest,
                                       'adapter_version': '1', 'training_bundle_sha256': payload.pop('bundle_sha256')})
            # The API response contains no gateway filesystem paths.
            preview = self.control.save_preview(source, action, revision, digest, payload)
            keep = True
            return preview
        except Problem:
            raise
        except (OSError, ValueError, KeyError, BadZipFile, subprocess.SubprocessError, struct.error, SyntaxError) as exc:
            raise Problem(422, 'TRAJECTORY_PREPARATION_FAILED', str(exc)[:1000]) from exc
        finally:
            if not keep:
                shutil.rmtree(work, ignore_errors=True)
