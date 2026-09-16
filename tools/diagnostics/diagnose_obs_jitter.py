"""Offline distribution and sensitivity diagnostics; never initializes robot transport."""
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'imports/server15/kaihetiao_wbto_dr_grouped/kaihetiao-wbto-dr-grouped20-perframe-from4900-env10240-10000/model_7100'
SOURCES = {
    'isaac': ROOT/'outputs/collection_acceptance/memory_20260911_01/isaac_final/collection',
    'sdk': ROOT/'outputs/collection_acceptance/shared_500hz_01/collection/data',
    'real': ROOT/'outputs/collection/real_20260911T155242_333261/data',
    'real_repeat': ROOT/'outputs/collection/real_20260911T154343_330485/data',
}

def main():
    torch.set_num_threads(1)
    model = torch.jit.load(str(BASE/'export_model_7100/policy.pt')).eval()
    state = model.state_dict()
    mean = state['0._mean'].numpy()[0]
    std = state['0._std'].numpy()[0] + float(model._modules['0'].eps)
    print('NORMALIZER', model._modules['0'].code, flush=True)
    interface = json.loads((BASE/'policy_interface.json').read_text())['observations']['actor']
    groups = interface['current_terms'] + interface['history_terms']
    def predict(obs):
        with torch.inference_mode():
            return .5*np.tanh(model(torch.tensor(obs.copy(), dtype=torch.float32)).numpy())
    data = {name: np.load(path/'raw/control.npy') for name,path in SOURCES.items()}
    report = {'sources': {k:str(v) for k,v in SOURCES.items()}, 'groups': {}, 'runs': {}}
    for name,a in data.items():
        report['runs'][name] = dict(rows=len(a), episodes=int(len(np.unique(a['episode']))))
    # Whole first episode, with identical reference phases sampled for distribution comparisons.
    first = {k:a[a['episode']==a['episode'][0]] for k,a in data.items()}
    common = sorted(set.intersection(*[set(a['frame'].astype(int)) for a in first.values()]))
    def phase_balance(a):
        return np.stack([a['obs'][np.flatnonzero(a['frame']==f)[0]] for f in common])
    matched = {k:phase_balance(a) for k,a in first.items()}
    rng = np.random.default_rng(42)
    for g in groups:
        name = g['name'];start=g['offset'];width=g.get('length',g.get('flattened_length'));sl=slice(start,start+width)
        result = {'distribution': {}, 'intervention': {}}
        for backend,obs in matched.items():
            z=(obs[:,sl]-mean[sl])/std[sl]
            result['distribution'][backend] = dict(normalized_rms=float(np.sqrt(np.mean(z*z))),abs_z_p99=float(np.percentile(abs(z),99)),fraction_abs_z_gt3=float(np.mean(abs(z)>3)))
        for backend in ['real','real_repeat','sdk']:
            a=data[backend];obs=a['obs'].astype(np.float32);baseline=predict(obs)
            # Filter each history slot consistently over policy ticks; reference inputs stay fixed.
            filtered=obs.copy()
            for i in range(1,len(obs)):
                filtered[i,sl]=.5*obs[i,sl]+.5*filtered[i-1,sl]
            changed=predict(filtered)
            db=np.diff(baseline,axis=0)[25:];dc=np.diff(changed,axis=0)[25:]
            base_rms=float(np.sqrt(np.mean(db*db)))
            change_rms=float(np.sqrt(np.mean(dc*dc)))
            # Fixed small direction perturbations, each coordinate 0.05 training std.
            sensitivity=[]
            for _ in range(4):
                delta=rng.choice([-1.,1.],size=width)*std[sl]*.05
                plus=obs.copy();minus=obs.copy();plus[:,sl]+=delta;minus[:,sl]-=delta
                sensitivity.append(float(np.sqrt(np.mean(((predict(plus)-predict(minus))/2)**2))))
            # Positive lag means input change preceded output change by lag*20 ms.
            x=np.sqrt(np.mean(np.diff(obs[:,sl],axis=0)**2,axis=1));y=np.sqrt(np.mean(np.diff(baseline,axis=0)**2,axis=1))
            corrs={}
            for lag in range(-3,4):
                xx=x[25:];yy=y[25:]
                if lag>0:xx,yy=xx[:-lag],yy[lag:]
                if lag<0:xx,yy=xx[-lag:],yy[:lag]
                corrs[str(lag)]=float(np.corrcoef(xx,yy)[0,1]) if xx.std()>1e-10 and yy.std()>1e-10 else None
            result['intervention'][backend]=dict(baseline_delta_rms=base_rms,filtered_delta_rms=change_rms,reduction_percent=100*(1-change_rms/base_rms),output_shift_rms=float(np.sqrt(np.mean((changed-baseline)**2))),small_perturbation_output_rms=float(np.mean(sensitivity)),lag_correlations=corrs)
        report['groups'][name]=result
        print(name, 'filter reduction real/repeat', *[round(result['intervention'][k]['reduction_percent'],2) for k in ['real','real_repeat']],flush=True)
    report['matched_frames']=list(map(int,common))
    report['limitations']=['Offline fixed recorded state/action histories, not a counterfactual closed-loop rollout.', 'Training normalizer statistics are moments, not a full training distribution.', 'Phase-matched samples use first occurrence in first episode.', 'EMA perturbations introduce lag and may create inconsistent cross-modal inputs; reductions do not establish a safe deployment filter.']
    output=ROOT/'outputs/diagnostics/obs_jitter_7100'
    output.mkdir(parents=True,exist_ok=True)
    with (output/'report_complete.json').open('x') as stream:json.dump(report,stream,indent=2)

if __name__=='__main__':main()
