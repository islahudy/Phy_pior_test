"""Final test-error curves across depth and nested training size."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .data import atomic_json,digest
from .evaluation import verify_selection,validate_test


def aggregate(root):
    root=Path(root)
    if not (root/'status.json').exists():raise ValueError('incomplete experiment')
    status=json.loads((root/'status.json').read_text())
    if not status.get('tests') or any(j['state']!='complete' for j in status['tests'].values()):
        raise ValueError('incomplete test grid')
    selected=verify_selection(root)
    if set(status['tests'])!=set(selected['models']):raise ValueError('test grid identity mismatch')
    rows=[]
    for name,entry in selected['models'].items():
        if digest(root/name/'test/summary.json')!=status['tests'][name]['summary_hash']:
            raise ValueError('test completion hash mismatch')
        test=validate_test(root,name,entry)
        training=json.loads((root/name/'training_summary.json').read_text());c=training['config']
        row={k:c[k] for k in ('group','train_count','depth','seed','width')}
        row.update(train_nmse=training['best']['train']['nmse'],validation_nmse=training['best']['validation']['nmse'],
                   test_nmse=test['test']['nmse'],test_mse=test['test']['mse'],test_rmse_rad_s=test['test']['rmse_rad_s'],
                   best_step=training['best_step'],completed_steps=training['completed_steps'],stop_reason=training['stop_reason'],
                   effective_epochs=training['effective_epochs'],seconds=training['training_seconds'],parameters=training['parameter_count'])
        rows.append(row)
    output=root/'aggregate';output.mkdir(exist_ok=False)
    with (output/'runs.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    sizes=sorted({r['train_count'] for r in rows});depths=sorted({r['depth'] for r in rows});scenes=sorted({r['group'] for r in rows})
    groups=[]
    for scene in scenes:
        for n in sizes:
            for depth in depths:
                subset=[r for r in rows if (r['group'],r['train_count'],r['depth'])==(scene,n,depth)]
                item={'group':scene,'train_count':n,'depth':depth}
                for metric in ('train_nmse','validation_nmse','test_nmse'):
                    v=[r[metric] for r in subset]
                    item[metric]={'mean':float(np.mean(v)),'sd':float(np.std(v,ddof=1)) if len(v)>1 else 0.}
                groups.append(item)
    labels={'S0':'2R / disk','S1':'3R / disk','S2':'3R / box','S3':'3R / two boxes','S4':'spatial 3R / box'}
    for metric in ('test_nmse','validation_nmse','train_nmse'):
        fig,axes=plt.subplots(1,len(sizes),figsize=(5*len(sizes),4.2),squeeze=False,layout='constrained')
        for ax,n in zip(axes[0],sizes):
            for i,scene in enumerate(scenes):
                values=[g for g in groups if g['group']==scene and g['train_count']==n]
                mean=np.array([g[metric]['mean'] for g in values]);sd=np.array([g[metric]['sd'] for g in values])
                ax.plot(depths,mean,'o-',color=f'C{i}',label=f'{scene}: {labels[scene]}')
                ax.fill_between(depths,np.maximum(0,mean-sd),mean+sd,color=f'C{i}',alpha=.13)
            ax.set(title=f'{n:,} training windows',xlabel='MLP hidden layers',ylabel=metric);ax.set_xticks(depths);ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8);fig.suptitle(f"{selected['profile']}: validation-selected models; fixed core normalization")
        for ext in ('png','svg'):fig.savefig(output/f'depth_{metric}.{ext}',dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for ax,depth in zip(axes.flat,depths):
        for i,scene in enumerate(scenes):
            values=[g for g in groups if g['group']==scene and g['depth']==depth]
            ax.errorbar(sizes,[g['test_nmse']['mean'] for g in values],yerr=[g['test_nmse']['sd'] for g in values],fmt='o-',capsize=3,label=scene,color=f'C{i}')
        ax.set(xscale='log',title=f'{depth} hidden layers',xlabel='Training windows',ylabel='Test NMSE');ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(depths):]:ax.set_visible(False)
    axes.flat[0].legend();fig.suptitle(f"{selected['profile']}: data scaling, fixed width256")
    for ext in ('png','svg'):fig.savefig(output/f'data_scale_test.{ext}',dpi=180)
    plt.close(fig)
    lines=['# Validation early stopping × data scaling','',f"Profile: {selected['profile']}; {len(rows)} completed fits and final tests.",
           'All models were frozen before test evaluation; normalization uses the shared smallest training prefix.',
           'Mean ± sample SD across training seeds; no test-based model selection.', '',
           '|Scene|Train N|Depth|Train NMSE|Validation NMSE|Test NMSE|','|---|---:|---:|---:|---:|---:|']
    for g in groups:
        cells=[f"{g[k]['mean']:.6f} ± {g[k]['sd']:.6f}" for k in ('train_nmse','validation_nmse','test_nmse')]
        lines.append(f"|{g['group']}|{g['train_count']}|{g['depth']}|"+'|'.join(cells)+'|')
    budget=sum(r['stop_reason']=='budget' for r in rows)
    lines+=['',f'{budget}/{len(rows)} runs reached the maximum budget; no convergence claim for these.',
            'Training time/exposure differs under the shared stopping rule. Larger depth also adds parameters.',
            'The test split has now been inspected; future adaptive changes require a new confirmation set.',
            '', '![Test versus depth](depth_test_nmse.png)','', '![Test versus data](data_scale_test.png)']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    atomic_json(output/'summary.json',{'profile':selected['profile'],'complete':True,'groups':groups,'runs':rows,
                'selection_hash':digest(root/'selection_manifest.json'),'test_summary_hashes':{str(root/n/'test/summary.json'):j['summary_hash'] for n,j in status['tests'].items()}})
