"""Complete-grid capacity curves and auditable machine-readable reports."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .model import experiment_grid, CONDITIONS, ARCHITECTURES, parameter_count
from .diagnostics import representative
from physical_prior.collection import atomic_json
from physical_prior.task_reporting import verify_assets
from physical_prior.validation import sha256_file
from physical_prior.physical_training import load_checkpoint


def aggregate_capacity(root,output):
    root,output=Path(root),Path(output)
    jobs=experiment_grid()
    if any(not (root/j['name']/'summary.json').is_file() for j in jobs):
        raise ValueError('complete54-run capacity grid required')
    if output.exists():
        raise FileExistsError(output)
    launch=json.loads((root/'launch.json').read_text())
    verify_assets(launch['assets'])
    rows,curves,hashes,paired={}, {}, {}, {}
    shared,diagnostic_indices=None,None
    for job in jobs:
        path=root/job['name']
        result=json.loads((path/'summary.json').read_text())
        config=result['config']
        if any(config[k]!=job[k] for k in ('condition','width','depth','seed')) or not result['complete'] or result['steps']!=20000:
            raise ValueError('capacity run identity/budget mismatch')
        expected=json.loads((root/'configs'/f"{job['name']}.json").read_text())
        if config!=expected or result['source_hashes']!=launch['source_hashes']:
            raise ValueError('capacity configuration/source changed')
        required={'config.json','provenance.json','metrics.jsonl','best.pt','last.pt',
                  'best_train_errors.npz','best_val_errors.npz','last_train_errors.npz','last_val_errors.npz'}
        if set(result['artifact_hashes'])!=required:
            raise ValueError('capacity artifact manifest incomplete')
        for filename,digest in result['artifact_hashes'].items():
            if not (path/filename).is_file() or sha256_file(path/filename)!=digest:
                raise ValueError('capacity artifact changed')
        identity=(result['data_fingerprint'],result['indices_hashes'],result['train_windows'],result['validation_windows'],result['curve_train_indices_hash'])
        if shared is not None and identity!=shared:
            raise ValueError('capacity data/curve windows not paired')
        shared=identity
        if result['train_windows']!=72149 or result['validation_windows']!=7925:
            raise ValueError('formal capacity counts differ')
        digest=result['sampling_sha256']
        if job['seed'] in paired and paired[job['seed']]!=digest:
            raise ValueError('architecture-dependent training samples')
        paired[job['seed']]=digest
        if result['parameters']!=parameter_count(job['condition'],job['width'],job['depth']):
            raise ValueError('incorrect capacity parameter count')
        curve=[json.loads(line) for line in (path/'metrics.jsonl').read_text().splitlines()]
        if [r['step'] for r in curve]!=list(range(0,20001,500)):
            raise ValueError('incomplete capacity curve')
        if result['selected_step']!=min(curve,key=lambda r:r['validation_mse'])['step']:
            raise ValueError('capacity checkpoint selection mismatch')
        for role,step in [('best',result['selected_step']),('last',20000)]:
            checkpoint=load_checkpoint(path/f'{role}.pt')
            row=next(r for r in curve if r['step']==step)
            if (checkpoint['config']!=config or checkpoint['step']!=step
                    or checkpoint['data_fingerprint']!=result['data_fingerprint']
                    or checkpoint['indices_hashes']!=result['indices_hashes']
                    or checkpoint['sampling_sha256']!=row['sampling_sha256']
                    or (role=='best' and checkpoint['selected_for']!='inverse_validation')
                    or not np.isclose(result[role]['val']['all']['mse'],row['validation_mse'],rtol=1e-5,atol=1e-9)):
                raise ValueError('capacity selected/last checkpoint identity or metric mismatch')
            for split in ('train','val'):
                with np.load(path/f'{role}_{split}_errors.npz') as errors:
                    count=result['train_windows'] if split=='train' else result['validation_windows']
                    if (len(errors['window_mse'])!=count or len(errors['groups'])!=count
                            or hashlib.sha256(errors['indices'].tobytes()).hexdigest()!=result['indices_hashes'][split]
                            or not np.isfinite(errors['window_mse']).all()
                            or not np.isclose(float(errors['window_mse'].mean()),result[role][split]['all']['mse'],rtol=1e-5,atol=1e-9)):
                        raise ValueError('capacity full-split error artifact mismatch')
        if representative(job):
            diagnostic=json.loads((path/'diagnostic/summary.json').read_text())
            if (diagnostic['checkpoint_hash']!=sha256_file(path/'best.pt')
                    or diagnostic['trajectories_hash']!=sha256_file(path/'diagnostic/trajectories.npz')
                    or diagnostic['data_fingerprint']!=result['data_fingerprint']
                    or diagnostic['source_hashes']!=launch['source_hashes'] or not diagnostic['replay_gate']['passed']):
                raise ValueError('capacity simulator artifact mismatch')
            if diagnostic_indices is not None and diagnostic['indices_hash']!=diagnostic_indices:
                raise ValueError('capacity simulator windows are not paired')
            diagnostic_indices=diagnostic['indices_hash']
            result['simulator_diagnostic']=diagnostic
            for name in ('summary.json','trajectories.npz'):
                hashes[str(path/'diagnostic'/name)]=sha256_file(path/'diagnostic'/name)
        rows[job['name']]=result
        curves[job['name']]=curve
        hashes[str(path/'summary.json')]=sha256_file(path/'summary.json')
    output.mkdir(parents=True)
    flat=[]
    for name,r in rows.items():
        flat.append({'name':name,**{k:r['config'][k] for k in ('condition','width','depth','seed')},
            'parameters':r['parameters'],'selected_step':r['selected_step'],
            **{f'{role}_{split}_{metric}':r[role][split]['all'][metric]
               for role in ('best','last') for split in ('train','val') for metric in ('mse','rmse','mae','rmse_rad_s')},
            'training_seconds':r['training_seconds'],'wall_seconds':r['wall_seconds'],'peak_cuda_bytes':r['peak_cuda_bytes']})
    with (output/'runs.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    grouped=[]
    for condition in CONDITIONS:
        for width,depth in ARCHITECTURES:
            subset=[r for r in flat if r['condition']==condition and r['width']==width and r['depth']==depth]
            grouped.append({'condition':condition,'width':width,'depth':depth,'parameters':subset[0]['parameters'],
                **{f'{field}_{stat}':float(getattr(np,stat)([r[field] for r in subset],**({'ddof':1} if stat=='std' else {})))
                   for field in ('best_train_mse','best_val_mse','last_val_mse','training_seconds','wall_seconds') for stat in ('mean','std')}})
    atomic_json(output/'summary.json',{'scope':'H10 inverse capacity, fixed update budget, train/validation only',
        'runs':rows,'groups':grouped,'source_hashes':hashes,'sampler_hashes':paired,
        'uncertainty':'seed sampleSD; each run includes1000 episode-group bootstrap CI, overlapping windows not independent'})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for condition in CONDITIONS:
        for axis,kind in zip(axes[:2],('width','depth')):
            points=sorted([r for r in grouped if r['condition']==condition and (r['depth']==3 if kind=='width' else r['width']==256)],key=lambda r:r[kind])
            axis.errorbar([r[kind] for r in points],[r['best_val_mse_mean'] for r in points],
                          yerr=[r['best_val_mse_std'] for r in points],marker='o',label=condition)
            axis.plot([r[kind] for r in points],[r['best_train_mse_mean'] for r in points],'--',alpha=.6)
            axis.set(xlabel=f'MLP {kind}',ylabel='Action reconstruction MSE')
        for kind,marker in [('width','o'),('depth','s')]:
            points=sorted([r for r in grouped if r['condition']==condition and (r['depth']==3 if kind=='width' else r['width']==256)],key=lambda r:r['parameters'])
            axes[2].errorbar([r['parameters'] for r in points],[r['best_val_mse_mean'] for r in points],
                            yerr=[r['best_val_mse_std'] for r in points],marker=marker,label=f'{condition} {kind}')
    axes[2].set(xscale='log',xlabel='Trainable parameters',ylabel='Validation MSE')
    for axis in axes:
        axis.legend(fontsize=7); axis.grid(alpha=.2)
    fig.suptitle('Solid: validation / dashed: training; bars: 3-seed SD')
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(output/f'capacity_error.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for condition in CONDITIONS:
        for width in (64,256,1024):
            group=[curves[f'{condition}_w{width}_d3_s{s}'] for s in (0,1,2)]
            for idx,xkey in enumerate(('step','wall_seconds')):
                axes[idx].plot(np.mean([[r[xkey] for r in c] for c in group],axis=0),
                               np.mean([[r['validation_mse'] for r in c] for c in group],axis=0),label=f'{condition} w{width}')
        points=sorted([r for r in grouped if r['condition']==condition and r['depth']==3],key=lambda r:r['width'])
        axes[2].plot([r['width'] for r in points],[r['best_val_mse_mean']-r['best_train_mse_mean'] for r in points],marker='o',label=condition)
    for axis,xlabel in zip(axes,('Updates','Wall seconds','Width')):
        axis.set_xlabel(xlabel); axis.legend(fontsize=6); axis.grid(alpha=.2)
    axes[0].set_ylabel('Validation MSE'); axes[1].set_ylabel('Validation MSE'); axes[2].set_ylabel('Validation minus training MSE')
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(output/f'learning_curves.{ext}',dpi=180)
    plt.close(fig)
    text=['# Inverse capacity report','','Fixed20k updates per run,54runs. This is capacity at matched updates, not matched compute. No test set used.',
          '','|Input|Width|Depth|Parameters|Train MSE|Validation MSE ± seed SD|','|---|---:|---:|---:|---:|---:|']
    for r in grouped:
        text.append(f"|{r['condition']}|{r['width']}|{r['depth']}|{r['parameters']}|{r['best_train_mse_mean']:.6f}|{r['best_val_mse_mean']:.6f} ± {r['best_val_mse_std']:.6f}|")
    text += ['','Full last-checkpoint metrics, strata, per-step errors, group confidence intervals, references and simulator diagnostics: summary.json. Raw run table: runs.csv.',
             '','Effect-only inversion can be ambiguous across initial states and action sequences. Reconstruction MSE alone does not measure achieved physical effects.',
             '','![Capacity](capacity_error.png)','','![Learning](learning_curves.png)']
    (output/'report.md').write_text('\n'.join(text)+'\n')
    return grouped
