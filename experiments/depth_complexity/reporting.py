"""Verify experiment identity before producing depth curves."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import GROUPS, DEPTHS, SEEDS
from .data import atomic_json, digest, load_dataset
from .training import DEFAULTS, resolved_config, source_assets, verify_assets

LABELS={'S0':'S0: planar 2R / disk','S1':'S1: planar 3R / disk','S2':'S2: planar 3R / box',
        'S3':'S3: planar 3R / two boxes','S4':'S4: spatial 3R / box'}


def validate_run(path,expected_config=None,expected_sources=None):
    path=Path(path)
    summary=json.loads((path/'summary.json').read_text())
    config=json.loads((path/'config.json').read_text())
    if summary['config']!=config or (expected_config is not None and config!=resolved_config(expected_config)):
        raise ValueError('run config mismatch')
    if set(summary['artifact_hashes'])!={'config.json','metrics.jsonl','best_fit.pt','last.pt'}:
        raise ValueError('incomplete artifact inventory')
    verify_assets({str(path/name):value for name,value in summary['artifact_hashes'].items()})
    if summary['source_hashes']!=(expected_sources or source_assets()):
        raise ValueError('run source inventory mismatch')
    verify_assets(summary['source_hashes'])
    dataset=Path(config['dataset'])
    if digest(dataset/'manifest.json')!=summary['dataset_hash']:
        raise ValueError('dataset hash mismatch')
    _,manifest=load_dataset(dataset)
    if manifest['group']!=config['group'] or summary['completed_steps']!=config['max_steps']:
        raise ValueError('run incomplete or dataset group mismatch')
    records=[json.loads(line) for line in (path/'metrics.jsonl').read_text().splitlines()]
    expected_steps=sorted(set(range(0,config['max_steps']+1,config['evaluation_interval']))|{config['max_steps']})
    if [r['step'] for r in records]!=expected_steps:
        raise ValueError('incomplete training records')
    best=min(records,key=lambda r:r['train']['nmse'])
    if best['step']!=summary['best_step'] or abs(best['train']['nmse']-summary['best']['train']['nmse'])>1e-6:
        raise ValueError('checkpoint selection mismatch')
    for name,role,step in [('best_fit.pt','minimum_full_train_nmse',summary['best_step']),
                          ('last.pt','terminal_training_state',config['max_steps'])]:
        checkpoint=torch.load(path/name,map_location='cpu',weights_only=False)
        if checkpoint['step']!=step or checkpoint['selection']!=role or checkpoint['config']!=config:
            raise ValueError('checkpoint identity mismatch')
        if checkpoint['source_hashes']!=summary['source_hashes'] or checkpoint['dataset_hash']!=summary['dataset_hash']:
            raise ValueError('checkpoint provenance mismatch')
    for role in ('best','last','baselines'):
        for split in ('train','validation','test'):
            if not np.isfinite(summary[role][split]['nmse']):
                raise ValueError('nonfinite reported metric')
    return summary


def plot_results(rows,output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if not rows:
        raise ValueError('no results to plot')
    for split in ('train','validation','test'):
        fig,ax=plt.subplots(figsize=(8.2,5))
        for index,group in enumerate(GROUPS):
            x=[]; means=[]; errors=[]
            for depth in DEPTHS:
                values=[r[f'{split}_nmse'] for r in rows if r['group']==group and r['depth']==depth]
                if values:
                    x.append(depth); means.append(np.mean(values)); errors.append(np.std(values,ddof=1) if len(values)>1 else 0.)
            if x:
                means=np.array(means); errors=np.array(errors)
                ax.plot(x,means,'o-',label=LABELS[group],color=f'C{index}')
                ax.fill_between(x,np.maximum(0,means-errors),means+errors,color=f'C{index}',alpha=.14)
        ax.set(xlabel='Number of MLP hidden layers (width = 256)',ylabel='Normalized action prediction MSE',
               title=f'{split.capitalize()} error at minimum-training-error checkpoint')
        ax.set_xticks(DEPTHS); ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.tight_layout()
        for suffix in ('png','svg'):fig.savefig(output/f'depth_{split}.{suffix}',dpi=180)
        plt.close(fig)


def validate_grid_identity(root,launch):
    root=Path(root)
    canonical=[{'name':f'{g}_d{d}_s{s}','group':g,'depth':d,'seed':s}
               for s in SEEDS for g in GROUPS for d in DEPTHS]
    if launch['jobs']!=canonical:
        raise ValueError('registered grid identity mismatch')
    for job in canonical:
        config=json.loads((root/'configs'/f"{job['name']}.json").read_text())
        expected={**DEFAULTS,**{k:v for k,v in job.items() if k!='name'},
                  'device':'cuda:0','dataset':str(root/'data'/job['group'])}
        if config!=expected:
            raise ValueError(f"grid config identity mismatch: {job['name']}")


def completed_summary(root,name,job):
    path=Path(root)/name/'summary.json'
    if job.get('state')!='complete' or digest(path)!=job.get('summary_hash'):
        raise ValueError(f'completed summary hash mismatch: {name}')
    return json.loads(path.read_text())


def aggregate(root):
    root=Path(root)
    names=[f'{g}_d{d}_s{s}' for s in SEEDS for g in GROUPS for d in DEPTHS]
    if not all((root/n/'summary.json').is_file() for n in names):
        raise ValueError('incomplete 90-run depth grid')
    launch=json.loads((root/'launch.json').read_text()); verify_assets(launch['assets'])
    validate_grid_identity(root,launch)
    verify_assets(json.loads((root/'inputs.json').read_text()))
    status=json.loads((root/'status.json').read_text())
    if set(status['jobs'])!=set(names):
        raise ValueError('completed job grid mismatch')
    rows=[]; runs={}; hashes={}; sampler={}
    for name in names:
        completed_summary(root,name,status['jobs'][name])
        config=json.loads((root/'configs'/f'{name}.json').read_text())
        result=validate_run(root/name,config,launch['source_hashes'])
        if (config['width']!=256 or config['max_steps']!=20000 or
                config['evaluation_interval']!=250 or config['batch_size']!=256):
            raise ValueError('nonformal configuration in final grid')
        data,manifest=load_dataset(config['dataset'])
        if manifest['counts']!={'train':1024,'validation':256,'test':512}:
            raise ValueError('nonformal dataset counts')
        pair=(config['group'],config['seed'])
        if pair in sampler and sampler[pair]!=result['sampler_hash']:
            raise ValueError('architecture sampling streams differ')
        sampler[pair]=result['sampler_hash']
        row={key:config[key] for key in ('group','depth','seed','width')}
        row.update(parameter_count=result['parameter_count'],best_step=result['best_step'],
                   still_improving=result['still_improving'],seconds=result['elapsed_seconds'])
        for split in ('train','validation','test'):
            row[f'{split}_nmse']=result['best'][split]['nmse']
            row[f'last_{split}_nmse']=result['last'][split]['nmse']
        rows.append(row); runs[name]=result; hashes[str(root/name/'summary.json')]=digest(root/name/'summary.json')
    output=root/'aggregate'; output.mkdir(exist_ok=False)
    with (output/'runs.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    plot_results(rows,output)
    fig,axes=plt.subplots(1,5,figsize=(20,3.6),sharey=False)
    for group,ax in zip(GROUPS,axes):
        for depth in DEPTHS:
            records=[json.loads(line) for line in (root/f'{group}_d{depth}_s0'/'metrics.jsonl').read_text().splitlines()]
            ax.plot([r['step'] for r in records],[r['train']['nmse'] for r in records],label=f'{depth} layers')
        ax.set(title=LABELS[group],xlabel='Updates',ylabel='Train NMSE'); ax.grid(alpha=.2)
    axes[0].legend(fontsize=7); fig.tight_layout()
    for suffix in ('png','svg'):fig.savefig(output/f'learning_curves.{suffix}',dpi=180)
    plt.close(fig)
    lines=['# Depth / physical scene complexity','',
           '90 fits; fixed width 256; mean ± sample SD over three initialization/sampling seeds.',
           'Main plot is training fit; held-out validation/test are separate. Selection uses train NMSE only.',
           'NMSE divides each action dimension by its train variance, averaging windows, time and active controls.',
           '', '| Group | Depth | Train NMSE | Validation NMSE | Test NMSE |', '|---|---:|---:|---:|---:|']
    groups=[]
    for group in GROUPS:
        for depth in DEPTHS:
            selected=[r for r in rows if r['group']==group and r['depth']==depth]
            item={'group':group,'depth':depth}
            for split in ('train','validation','test'):
                values=[r[f'{split}_nmse'] for r in selected]
                item[split]={'mean':float(np.mean(values)),'std':float(np.std(values,ddof=1))}
            groups.append(item)
            cells=[f"{item[s]['mean']:.5f} ± {item[s]['std']:.5f}" for s in ('train','validation','test')]
            lines.append(f'| {group} | {depth} | '+ ' | '.join(cells)+' |')
    lines+=['','Endpoint effects do not uniquely identify ten actions. Larger depth also increases parameters.',
            'S4 changes physical constraints and support dynamics along with spatial motion; no scalar difficulty ordering is assumed.',
            f"{sum(r['still_improving'] for r in rows)}/90 fits improved >2% in train NMSE over the last 10% of updates; these are not convergence claims."]
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    atomic_json(output/'summary.json',{'runs':runs,'groups':groups,'summary_hashes':hashes,'complete':True})
