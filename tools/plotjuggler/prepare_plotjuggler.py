"""Create a PlotJuggler bundle from Isaac, SDK and optional real memory captures."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def build(isaac, sdk, output, real=None):
    output.mkdir(parents=True, exist_ok=False)
    files, series, origins = [], set(), {}
    wanted = {'ref_q','ref_dq','measured_q','measured_dq','target_q','sent_q','tau_est',
              'applied_torque','computed_torque','gyro_b','base_quat_w','base_pos_w',
              'base_lin_vel_w','ref_base_pos_w','ref_base_quat_w','ref_base_lin_vel_w',
              'step','episode','cycle','frame','reward','failed','timeout','state_age_s',
              'control_elapsed_s','overrun_s'}
    joint_fields = {'ref_q','ref_dq','measured_q','measured_dq','target_q','sent_q','tau_est','applied_torque','computed_torque'}

    def save(name, times, columns):
        times = np.asarray(times)
        if not np.isfinite(times).all() or np.any(np.diff(times)<0):
            raise ValueError('Invalid time axis: '+name)
        path = output/(name+'.csv')
        with path.open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time_s', *columns])
            writer.writerows(zip(times, *columns.values()))
        files.append(path)
        series.update(columns)

    names_by_backend = {}
    sources = [('Isaac',isaac), ('SDK',sdk)] + ([('Real',real)] if real else [])
    labels = [label for label, _ in sources]
    for label, directory in sources:
        meta = json.loads((directory/'metadata.json').read_text())
        names = meta['joint_names']
        names_by_backend[label] = names
        expected = {'Isaac':'isaaclab','SDK':'sdk_sim2sim','Real':'real'}[label]
        if meta['backend'] != expected or len(names) != 12 or len(set(names)) != 12:
            raise ValueError('Wrong backend/joint metadata')
        control = np.load(directory/'raw/control.npy', mmap_mode='r', allow_pickle=False)
        origin = float(control['host_monotonic_s'][0])
        sim_origin = float(control['sim_time_s'][0]) if label=='Isaac' else 0
        origins[label] = dict(directory=str(directory), host_origin=origin,
                              model_sha256=meta['model_sha256'], rows=len(control),
                              clock='simulation seconds' if label=='Isaac' else 'host elapsed seconds')
        tables = ['control','post_physics','timing'] if label=='Isaac' else ['control','feedback','commands','timing']
        control_times = control['sim_time_s']-sim_origin if label=='Isaac' else control['host_monotonic_s']-origin
        for table in tables:
            data = np.load(directory/'raw'/f'{table}.npy', mmap_mode='r', allow_pickle=False)
            if table=='timing':
                steps = data['step'].astype(int)
                if np.any(steps<0) or np.any(steps>=len(control)) or not np.array_equal(control['step'][steps], steps):
                    raise ValueError('Timing/control step mismatch')
                times = control_times[steps]
            else:
                times = data['sim_time_s']-sim_origin if label=='Isaac' else data['host_monotonic_s']-origin
            columns = {}
            for field in data.dtype.names:
                if field not in wanted or data.dtype[field].base.kind not in 'biuf':
                    continue
                # Encoded strings are deliberately not part of the allowlist.
                values = data[field]
                if not np.isfinite(values).any():
                    continue
                for index in np.ndindex(values.shape[1:]):
                    suffix = '/'+names[index[0]] if field in joint_fields else ''.join('/'+str(i) for i in index)
                    column = values[(slice(None),)+index].astype(float)
                    key = field
                    if field.endswith('_s'):
                        column = column*1000
                        key = field[:-2]+'_ms'
                    columns[f'{label}/{table}/{key}{suffix}'] = column
            if table=='control':
                for i, joint in enumerate(names):
                    columns[f'{label}/control/q_error/{joint}'] = data['measured_q'][:,i]-data['ref_q'][:,i]
            if table=='commands':
                columns[f'{label}/commands/send_interval_ms'] = np.r_[np.nan, np.diff(times)*1000]
                columns[f'{label}/commands/target_interval_ms'] = np.full(len(times), 1000/meta.get('lowcmd_target_hz',500))
            if table=='timing':
                columns[f'{label}/timing/budget_ms'] = np.full(len(times),meta['control_dt']*1000)
            save(label+'_'+table, times, columns)
            if label=='Isaac' and table=='post_physics':
                # Target belongs to the beginning of the action, not its end.
                steps = data['step'].astype(int)
                if not np.array_equal(control['step'][steps],steps):
                    raise ValueError('Post/control step mismatch')
                save('Isaac_target',control_times[steps],{
                    f'Isaac/target/target_q/{joint}':data['target_q'][:,i] for i,joint in enumerate(names)})
    if any(set(names_by_backend['Isaac']) != set(names_by_backend[label]) for label in labels):
        raise ValueError('Different robots/joint names')

    root = ET.Element('root')
    tabs = ET.SubElement(root,'tabbed_widget',name='Main Window',parent='main_window')
    count = 0
    def tab(title, rows):
        nonlocal count
        container = ET.SubElement(ET.SubElement(tabs,'Tab',containers='1',tab_name=title),'Container')
        vertical = ET.SubElement(container,'DockSplitter',orientation='|',count=str(len(rows)),sizes=';'.join(['1']*len(rows)))
        for row in rows:
            horizontal = ET.SubElement(vertical,'DockSplitter',orientation='-',count=str(len(row)),sizes=';'.join(['1']*len(row)))
            for name, curves, limits in row:
                count += 1
                area = ET.SubElement(horizontal,'DockArea',name=name)
                plot = ET.SubElement(area,'plot',mode='TimeSeries',style='Lines',flip_x='false',flip_y='false',line_width='1.5')
                ET.SubElement(plot,'range',left='0',right='6',bottom=str(limits[0]),top=str(limits[1]))
                ET.SubElement(plot,'limitY')
                for curve,color in curves:
                    if curve not in series:
                        raise ValueError('Layout references missing series: '+curve)
                    ET.SubElement(plot,'curve',name=curve,color=color)
    blue, green, orange, purple = '#2878b5','#2a9d62','#ef8a17','#9b59b6'
    for leg in ('FL','FR','RL','RR'):
        rows=[]
        for joint_type, limits in [('hip',(-.8,.8)),('thigh',(-.5,2.5)),('calf',(-3.,-.3))]:
            joint=f'{leg}_{joint_type}_joint'
            rows.append([
                (f'Isaac {joint} [rad]',[(f'Isaac/control/ref_q/{joint}',blue),(f'Isaac/control/measured_q/{joint}',green),(f'Isaac/target/target_q/{joint}',orange)],limits),
                (f'SDK {joint} [rad]',[(f'SDK/control/ref_q/{joint}',blue),(f'SDK/feedback/measured_q/{joint}',green),(f'SDK/control/target_q/{joint}',orange),(f'SDK/commands/sent_q/{joint}',purple)],limits)])
            if real:
                rows[-1].append((f'Real {joint} [rad]',[(f'Real/control/ref_q/{joint}',blue),(f'Real/feedback/measured_q/{joint}',green),(f'Real/control/target_q/{joint}',orange),(f'Real/commands/sent_q/{joint}',purple)],limits))
        tab(leg+' Position [rad]',rows)
    for kind,title,limits in [('velocity','Velocity [rad_s]',(-15,15)),('torque','Torque [Nm]',(-45,45)),('error','Position error [rad]',(-.5,.5))]:
        rows=[]
        for joint_type in ('hip','thigh','calf'):
            row=[]
            for leg in ('FL','FR','RL','RR'):
                joint=f'{leg}_{joint_type}_joint'
                fields = (f'Isaac/control/measured_dq/{joint}',f'SDK/feedback/measured_dq/{joint}') if kind=='velocity' else (f'Isaac/post_physics/applied_torque/{joint}',f'SDK/feedback/tau_est/{joint}') if kind=='torque' else (f'Isaac/control/q_error/{joint}',f'SDK/control/q_error/{joint}')
                row.append((joint,[(fields[0],blue),(fields[1],orange)],limits))
                if real:
                    field = f'Real/feedback/measured_dq/{joint}' if kind=='velocity' else f'Real/feedback/tau_est/{joint}' if kind=='torque' else f'Real/control/q_error/{joint}'
                    row[-1][1].append((field,purple))
            rows.append(row)
        tab(title,rows)
    tab('Timing and episodes',[
        [(label+' control work [ms]',[(f'{label}/timing/control_elapsed_ms',blue),(f'{label}/timing/budget_ms',orange)],(0,50)) for label in ('Isaac','SDK')],
        [('SDK send interval [ms]',[('SDK/commands/send_interval_ms',purple),('SDK/commands/target_interval_ms',orange)],(0,15)),('SDK feedback age [ms]',[('SDK/control/state_age_ms',green)],(0,30))],
        [(label+' episode and frame',[(f'{label}/control/episode',purple),(f'{label}/control/frame',blue)],(0,160)) for label in ('Isaac','SDK')]])
    if real:
        tab('Real timing and phase',[
            [('Real work [ms]', [('Real/timing/control_elapsed_ms',purple),('Real/timing/budget_ms',orange)],(0,50)),('Real feedback age [ms]',[('Real/control/state_age_ms',purple)],(0,30))],
            [('Real send interval [ms]',[('Real/commands/send_interval_ms',purple),('Real/commands/target_interval_ms',orange)],(0,15)),('Real frame and episode',[('Real/control/frame',purple),('Real/control/episode',blue)],(0,160))]])
    ET.SubElement(tabs,'currentTabIndex',index='0')
    ET.SubElement(root,'use_relative_time_offset',enabled='0')
    plugins=ET.SubElement(root,'Plugins')
    plugin=ET.SubElement(plugins,'plugin',ID='DataLoad CSV')
    ET.SubElement(plugin,'parameters',time_axis='time_s',delimiter='0',skip_rows='0')
    loaded=ET.SubElement(root,'previouslyLoaded_Datafiles')
    for path in files:
        info=ET.SubElement(loaded,'fileInfo',filename=str(path.resolve()),prefix='')
        plugin=ET.SubElement(info,'plugin',ID='DataLoad CSV')
        ET.SubElement(plugin,'parameters',time_axis='time_s',delimiter='0',skip_rows='0')
    ET.SubElement(root,'customMathEquations')
    ET.SubElement(root,'snippets')
    ET.indent(root)
    layout=output/('isaac_sdk_real.xml' if real else 'isaac_sdk.xml')
    ET.ElementTree(root).write(layout,encoding='UTF-8',xml_declaration=True)
    report=dict(layout=str(layout.resolve()),tabs=9 if real else 8,plots=count,series=len(series),sources=origins,
        alignment='Each source starts at its first policy sample: Isaac simulation seconds, SDK/Real host elapsed seconds. No resampling or phase warping. Setup is negative time. Isaac resets can diverge from SDK/Real phase.',
        torque_caveat='Isaac applied actuator torque, SDK bridge tau_est, and Real estimated tau_est have different sources; not calibrated hardware torque.',
        target_alignment='Isaac post_physics target reassigned to its matching pre-action step time; state samples remain at original times.')
    (output/'bundle.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isaac',type=Path,default=ROOT/'outputs/collection_acceptance/memory_20260911_01/isaac_final/collection')
    parser.add_argument('--sdk',type=Path,default=ROOT/'outputs/collection_acceptance/shared_500hz_01/collection/data')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/plotjuggler/isaac_sdk_01')
    parser.add_argument('--real',type=Path,help='Real capture data directory with metadata.json and raw/*.npy')
    args=parser.parse_args()
    build(args.isaac.resolve(),args.sdk.resolve(),args.output.resolve(),args.real.resolve() if args.real else None)
