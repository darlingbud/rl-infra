"""Inline transport validation independent of conversion dependencies or networking."""
import base64
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from training_console.adapters.motions import MotionIntake, MAX_INLINE_INPUT
from training_console.control import ControlStore
from training_console.preview.protocol import Problem
from training_console.settings import Settings


def small_npz():
    buffer=io.BytesIO()
    header=repr({'descr':'<f4','fortran_order':False,'shape':(1,)}).encode()+b'\n'
    with ZipFile(buffer,'w') as archive:
        archive.writestr('qpos.npy',b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header+b'\x00'*4)
    return buffer.getvalue()


class InlineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.settings=Settings(repository_root=str(self.root),allowed_asset_hosts=[])
        self.control=ControlStore(self.root,self.settings)
        self.intake=MotionIntake(self.root,self.settings,self.control)
        self.raw=small_npz()
        self.body={'trajectory_revision':'rev1','template_id':'mimic_action_delivery_v1',
            'trajectory':{'format':'keyframe_studio_npz_v1','size_bytes':len(self.raw),
              'sha256':hashlib.sha256(self.raw).hexdigest(),'data_base64':base64.b64encode(self.raw).decode()}}

    def tearDown(self):self.control.close();self.temp.cleanup()

    def convert(self,command,**kwargs):
        work=Path(command[command.index('--work')+1])
        (work/'preview.json').write_text(json.dumps({'bundle_sha256':'b'*64,'config_hash':'c'*64,'summary':{}}))
        return SimpleNamespace(returncode=0)

    def prepare(self,body=None):return self.intake.prepare('board','inline-action',body or self.body)

    def assert_no_inputs(self):self.assertFalse(list((self.root/'inputs').glob('*')))

    def test_valid_inline_prioritizes_bytes_and_never_constructs_http_client(self):
        self.body['trajectory']['download_url']='not-even-a-valid-url'
        with patch('training_console.adapters.motions.build_opener',side_effect=AssertionError('Unexpected HTTP')), \
             patch('training_console.adapters.motions.subprocess.run',side_effect=self.convert):
            result=self.prepare()
        self.assertTrue(result['compatible'])
        self.assertEqual(result['trajectory_sha256'],hashlib.sha256(self.raw).hexdigest())
        self.assertEqual((self.root/'inputs'/result['input_id']/'source.npz').read_bytes(),self.raw)

    def test_invalid_content_has_no_fallback_no_http_and_no_input_files(self):
        cases=[{'data_base64':'%%%bad%%%'},{'data_base64':None},{'data_base64':''},
               {'data_base64':12},{'data_base64':'éé=='},
               {'data_base64':self.body['trajectory']['data_base64']+'\n'},
               {'sha256':'0'*64},{'size_bytes':len(self.raw)+1},
               {'size_bytes':MAX_INLINE_INPUT+1},{'size_bytes':True}]
        for changes in cases:
            body=json.loads(json.dumps(self.body));body['trajectory'].update(download_url='https://forbidden.example/source.npz',**changes)
            with self.subTest(changes=list(changes)),patch('training_console.adapters.motions.build_opener',side_effect=AssertionError('Unexpected HTTP')):
                with self.assertRaises(Problem) as caught:self.prepare(body)
                self.assertEqual(caught.exception.status,422)
                self.assert_no_inputs()
        body=json.loads(json.dumps(self.body));body['trajectory']['data_base64']='!'
        with self.assertRaises(Problem) as caught:self.prepare(body)
        self.assertEqual(caught.exception.code,'ASSET_SOURCE_REJECTED')

    def test_encoded_budget_is_checked_before_decode(self):
        with patch('training_console.adapters.motions.MAX_INLINE_BASE64',4),patch('training_console.adapters.motions.base64.b64decode',side_effect=AssertionError('Must bound before allocating')):
            with self.assertRaises(Problem):self.prepare()
        self.assert_no_inputs()

    def test_actual_decoded_size_enforces_budget_even_if_declared_size_is_small(self):
        self.body['trajectory']['size_bytes']=1
        with patch('training_console.adapters.motions.MAX_INLINE_INPUT',len(self.raw)-1):
            with self.assertRaises(Problem):self.prepare()
        self.assert_no_inputs()

    def test_exact_size_boundary_is_accepted(self):
        with patch('training_console.adapters.motions.MAX_INLINE_INPUT',len(self.raw)),patch('training_console.adapters.motions.subprocess.run',side_effect=self.convert):
            self.assertTrue(self.prepare()['compatible'])

    def test_missing_both_sources_is_rejected(self):
        del self.body['trajectory']['data_base64']
        with self.assertRaises(Problem) as caught:self.prepare()
        self.assertIn('data_base64',caught.exception.message);self.assert_no_inputs()

    def test_format_and_conversion_failures_remove_work_directory(self):
        with patch('training_console.adapters.motions.subprocess.run',return_value=SimpleNamespace(returncode=1,stderr='conversion failed',stdout='')):
            with self.assertRaises(Problem) as caught:self.prepare()
        self.assertEqual(caught.exception.code,'TRAJECTORY_CONVERSION_FAILED');self.assert_no_inputs()
        self.raw=b'not-npz';self.body['trajectory'].update(data_base64=base64.b64encode(self.raw).decode(),size_bytes=len(self.raw),sha256=hashlib.sha256(self.raw).hexdigest())
        with self.assertRaises(Problem):self.prepare()
        self.assert_no_inputs()

    def test_url_mode_still_requires_asset_host_allowlist(self):
        del self.body['trajectory']['data_base64'];self.body['trajectory']['download_url']='https://forbidden.example/source.npz'
        with patch('training_console.adapters.motions.build_opener',side_effect=AssertionError('Must reject before HTTP')):
            with self.assertRaises(Problem) as caught:self.prepare()
        self.assertEqual(caught.exception.code,'ASSET_SOURCE_REJECTED');self.assert_no_inputs()


if __name__=='__main__':unittest.main()
