import csv
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('plotjuggler_onnx', ROOT/'tools/plotjuggler/plotjuggler_onnx.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_single_real_and_paired_layout(tmp_path):
    real, sdk = tmp_path/'real.csv', tmp_path/'sdk.csv'
    fields = [f'{field}_{joint}' for field in ('ref_q','measured_q','target_q','measured_dq','action')
              for joint in module.JOINTS]
    for path, time_field in ((real,'time'),(sdk,'wall_time_s')):
        with path.open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow([time_field,*fields])
            writer.writerow([0,*([0]*len(fields))])
    for other, name in ((None,'onnx_real'),(sdk,'onnx_real_sdk')):
        output = tmp_path/name
        module.build(real,other,output)
        tree = ET.parse(output/(name+'.xml'))
        curves = [item.get('name') for item in tree.findall('.//curve')]
        assert curves and all(c.startswith(('Real/','SDK/')) for c in curves)
        assert any(c.startswith('SDK/') for c in curves) == (other is not None)
        assert len(tree.findall('.//fileInfo')) == (1 if other is None else 2)
        assert real.read_text().startswith('time,ref_q_')
