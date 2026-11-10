#!/usr/bin/env python3
"""Build a prefixed PlotJuggler layout for flat ONNX real/SDK CSV logs."""
import argparse
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path

JOINTS = ('FL_hip_joint','FL_thigh_joint','FL_calf_joint','FR_hip_joint','FR_thigh_joint','FR_calf_joint',
          'RL_hip_joint','RL_thigh_joint','RL_calf_joint','RR_hip_joint','RR_thigh_joint','RR_calf_joint')

def headers(path):
    with path.open(newline='') as f:
        return next(csv.reader(f))

def build(real, sdk, output):
    output.mkdir(parents=True, exist_ok=False)
    sources = [('Real', real)] + ([('SDK', sdk)] if sdk is not None else [])
    prefixes = ('SDK', 'Real') if sdk is not None else ('Real',)
    series = set()
    root = ET.Element('root')
    tabs = ET.SubElement(root, 'tabbed_widget', name='Main Window', parent='main_window')

    def curve(prefix, field, joint):
        name = f'{prefix}/{field}_{joint}'
        if name not in series:
            raise ValueError(f'missing curve: {name}')
        return name

    # Match prepare_plotjuggler.py: names live in derived CSV headers, while
    # fileInfo.prefix stays empty. Do not depend on loader prefix conventions.
    files = []
    for prefix, path in sources:
        derived = output / (prefix + '_control.csv')
        with path.open(newline='') as src, derived.open('x', newline='') as dst:
            reader = csv.DictReader(src)
            time_field = 'time' if 'time' in reader.fieldnames else 'wall_time_s'
            fields = [h for h in reader.fieldnames if h != time_field]
            names = [f'{prefix}/{h}' for h in fields]
            writer = csv.writer(dst)
            writer.writerow(['time_s', *names])
            previous = origin = None
            for row in reader:
                stamp = float(row[time_field])
                if not math.isfinite(stamp) or (previous is not None and stamp < previous):
                    raise ValueError('Invalid time axis: ' + str(path))
                if origin is None:
                    origin = stamp
                writer.writerow([stamp - origin, *[row[h] for h in fields]])
                previous = stamp
            if origin is None:
                raise ValueError('Empty data: ' + str(path))
            series.update(names)
        files.append(derived)

    def add_tab(title, rows):
        tab = ET.SubElement(tabs, 'Tab', containers='1', tab_name=title)
        container = ET.SubElement(tab, 'Container')
        vertical = ET.SubElement(container, 'DockSplitter', orientation='|', count=str(len(rows)), sizes=';'.join('1' for _ in rows))
        for row in rows:
            horizontal = ET.SubElement(vertical, 'DockSplitter', orientation='-', count=str(len(row)), sizes=';'.join('1' for _ in row))
            for title2, curves, limits in row:
                area = ET.SubElement(horizontal, 'DockArea', name=title2)
                plot = ET.SubElement(area, 'plot', mode='TimeSeries', style='Lines', flip_x='false', flip_y='false', line_width='1.5')
                ET.SubElement(plot, 'range', left='0', right='6', bottom=str(limits[0]), top=str(limits[1]))
                ET.SubElement(plot, 'limitY')
                for name, color in curves:
                    ET.SubElement(plot, 'curve', name=name, color=color)

    for leg in ('FL', 'FR', 'RL', 'RR'):
        rows = []
        for kind, limits in [('hip',(-.8,.8)), ('thigh',(-.5,2.5)), ('calf',(-3.,-.3))]:
            joint = f'{leg}_{kind}_joint'
            row = []
            for prefix in prefixes:
                curves = [(curve(prefix, field, joint), color) for field, color in
                          [('ref_q','#2878b5'), ('measured_q','#2a9d62'), ('target_q','#ef8a17')]]
                if f'{prefix}/sent_q_{joint}' in series:
                    curves.append((curve(prefix,'sent_q',joint), '#9b59b6'))
                row.append((f'{prefix} {joint} [rad]', curves, limits))
            rows.append(row)
        add_tab(leg + ' Position [rad]', rows)

    for field, title, limits in [('measured_dq','Velocity [rad/s]',(-25,25)), ('action','Action',(-3,3))]:
        rows = []
        for kind in ('hip', 'thigh', 'calf'):
            row = []
            for leg in ('FL', 'FR', 'RL', 'RR'):
                joint = f'{leg}_{kind}_joint'
                curves = [(curve('Real', field, joint), '#9b59b6')]
                if sdk is not None:
                    curves.append((curve('SDK', field, joint), '#2878b5'))
                row.append((f'{field} {joint}', curves, limits))
            rows.append(row)
        add_tab(title, rows)

    ET.SubElement(tabs, 'currentTabIndex', index='0')
    ET.SubElement(root, 'use_relative_time_offset', enabled='0')
    plugins = ET.SubElement(root, 'Plugins')
    plugin = ET.SubElement(plugins, 'plugin', ID='DataLoad CSV')
    ET.SubElement(plugin, 'parameters', time_axis='time_s', delimiter='0', skip_rows='0')
    loaded = ET.SubElement(root, 'previouslyLoaded_Datafiles')
    for path in files:
        info = ET.SubElement(loaded, 'fileInfo', filename=str(path.resolve()), prefix='')
        p = ET.SubElement(info, 'plugin', ID='DataLoad CSV')
        ET.SubElement(p, 'parameters', time_axis='time_s', delimiter='0', skip_rows='0')
    ET.SubElement(root, 'customMathEquations')
    ET.SubElement(root, 'snippets')
    ET.indent(root)
    layout = output / ('onnx_real_sdk.xml' if sdk is not None else 'onnx_real.xml')
    ET.ElementTree(root).write(layout, encoding='UTF-8', xml_declaration=True)
    print(layout)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('real', type=Path)
    p.add_argument('sdk', type=Path, nargs='?')
    p.add_argument('--output', type=Path, default=Path('outputs/plotjuggler/onnx_real_sdk'))
    a = p.parse_args()
    if not a.real.is_file() or (a.sdk is not None and not a.sdk.is_file()):
        p.error('inputs must be CSV files')
    build(a.real.resolve(), a.sdk.resolve() if a.sdk is not None else None, a.output.resolve())
