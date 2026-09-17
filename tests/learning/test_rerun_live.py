import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

TOOLS = Path(__file__).resolve().parents[2]/'tools/diagnostics'
sys.path.insert(0,str(TOOLS))
import rerun_live
import rerun_model


class LocalModelsTests(unittest.TestCase):
    def test_recording_from_training_not_shell_wrapper(self):
        cmd = '/env/bin/python -m sim2real.cli.train --rerun-url localhost:19876 --rerun-recording-id example'
        self.assertEqual(rerun_live.active_recording('bash -c '+cmd+'\n'+cmd),'example')
        for data in ('',cmd+'\n'+cmd):
            with self.assertRaises(ValueError):
                rerun_live.active_recording(data)

    def test_save_never_connects_to_remote(self):
        rr, blueprint = MagicMock(), MagicMock()
        with patch.dict(sys.modules,{'rerun':rr,'rerun.blueprint':blueprint}), \
             patch.object(Path,'read_text',return_value='[]'):
            rerun_model.publish(Path('/unused'),None,'example',output=Path('/tmp/example.rrd'))
        rr.save.assert_called_once_with('/tmp/example.rrd')
        rr.connect_tcp.assert_not_called()
        rr.get_global_data_recording.return_value.flush.assert_called_once()
