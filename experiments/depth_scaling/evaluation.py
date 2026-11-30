"""Freeze every validation-selected model before releasing final-test evaluation."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import atomic_json,digest,verify_assets,manifest,normalizers,load_test
from .training import validate_training,DepthInverse,tensors,score


def freeze_selection(root,jobs,launch):
    from .queue import canonical_configs,verify_launch
    root=Path(root);expected=canonical_configs(root,launch['profile'])
    if set(jobs)!=set(expected) or any(j['state']!='complete' for j in jobs.values()):
        raise ValueError('all registered training jobs must be complete before test release')
    verify_launch(launch);verify_assets(json.loads((root/'inputs.json').read_text()))
    selected={}
    for name,config in expected.items():
        path=root/name
        if digest(path/'training_summary.json')!=jobs[name].get('training_summary_hash'):
            raise ValueError('training completion hash mismatch')
        summary=validate_training(path,config,launch['source_hashes'])
        selected[name]={'checkpoint_hash':digest(path/'best_validation.pt'),
                        'training_summary_hash':digest(path/'training_summary.json'),
                        'config_hash':digest(path/'config.json'),'dataset_hash':summary['dataset_hash'],
                        'dataset':config['dataset'],'best_step':summary['best_step']}
    value={'profile':launch['profile'],'created_at':time.time(),'models':selected,
           'source_hashes':launch['source_hashes'],'launch_hash':digest(root/'launch.json'),
           'inputs_hash':digest(root/'inputs.json')}
    with (root/'selection_manifest.json').open('x') as stream:json.dump(value,stream,indent=2)
    with (root/'selection_release.json').open('x') as stream:
        json.dump({'selection_hash':digest(root/'selection_manifest.json'),'model_count':len(selected)},stream,indent=2)
    return value


def verify_selection(root):
    root=Path(root)
    if not (root/'selection_release.json').exists():
        raise ValueError('selection has not been frozen; test is sealed')
    release=json.loads((root/'selection_release.json').read_text())
    if digest(root/'selection_manifest.json')!=release['selection_hash']:
        raise ValueError('selection hash mismatch')
    value=json.loads((root/'selection_manifest.json').read_text())
    if digest(root/'launch.json')!=value['launch_hash'] or digest(root/'inputs.json')!=value['inputs_hash']:
        raise ValueError('selection launch/input hash mismatch')
    verify_assets(value['source_hashes']);verify_assets(json.loads((root/'inputs.json').read_text()))
    from .queue import canonical_configs
    if set(value['models'])!=set(canonical_configs(root,value['profile'])) or release['model_count']!=len(value['models']):
        raise ValueError('incomplete selection grid')
    return value


def verify_selected_artifacts(root,name,entry):
    root=Path(root)
    verify_assets({str(root/name/'best_validation.pt'):entry['checkpoint_hash'],
                   str(root/name/'training_summary.json'):entry['training_summary_hash'],
                   str(root/name/'config.json'):entry['config_hash'],
                   str(Path(entry['dataset'])/'manifest.json'):entry['dataset_hash']})


def evaluate_selected(root,name,device='cpu'):
    root=Path(root);selection=verify_selection(root);entry=selection['models'][name]
    verify_selected_artifacts(root,name,entry)
    output=root/name/'test';output.mkdir(exist_ok=False)
    checkpoint=torch.load(root/name/'best_validation.pt',map_location='cpu',weights_only=False)
    config=checkpoint['config'];meta=manifest(entry['dataset'])
    if checkpoint['selection']!='minimum_validation_nmse' or checkpoint['step']!=entry['best_step']:
        raise ValueError('test checkpoint selection mismatch')
    if checkpoint['normalizers']!=normalizers(entry['dataset']):raise ValueError('test normalizer mismatch')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=DepthInverse(checkpoint['normalizers'],meta['action_dim'],config['depth'],config['width']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    arrays=load_test(entry['dataset']);batch=tensors(arrays,device)
    metrics,errors=score(model,batch,return_rows=True)
    baseline=((arrays['actions']-np.asarray(checkpoint['normalizers']['action_mean']))/
              np.asarray(checkpoint['normalizers']['action_scale']))**2
    np.savez_compressed(output/'per_window.npz',episode_ids=arrays['episode_ids'],strata=arrays['strata'],
                        nmse=errors[:,0],mse=errors[:,1],mae=errors[:,2])
    result={'name':name,'config':config,'test':metrics,'mean_action_baseline_nmse':float(baseline.mean()),
            'checkpoint_hash':entry['checkpoint_hash'],'dataset_hash':entry['dataset_hash'],
            'selection_hash':digest(root/'selection_manifest.json'),'selected_step':entry['best_step'],
            'per_window_hash':digest(output/'per_window.npz'),'device':device,'torch_version':torch.__version__}
    verify_selected_artifacts(root,name,entry);verify_selection(root)
    atomic_json(output/'summary.json',result)
    return result


def validate_test(root,name,entry):
    root=Path(root);verify_selected_artifacts(root,name,entry)
    result=json.loads((root/name/'test/summary.json').read_text())
    if result['selection_hash']!=digest(root/'selection_manifest.json') or result['checkpoint_hash']!=entry['checkpoint_hash'] or result['dataset_hash']!=entry['dataset_hash']:
        raise ValueError('test provenance mismatch')
    path=root/name/'test/per_window.npz'
    if digest(path)!=result['per_window_hash']:raise ValueError('test row hash mismatch')
    with np.load(path,allow_pickle=False) as archive:
        if len(archive['nmse'])!=result['test']['count'] or not np.isfinite(archive['nmse']).all():
            raise ValueError('test count/finite mismatch')
        if not np.isclose(archive['nmse'].mean(),result['test']['nmse'],rtol=1e-12):
            raise ValueError('test metric mismatch')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--name',required=True);parser.add_argument('--device',default='cpu')
    args=parser.parse_args();evaluate_selected(args.root,args.name,args.device)
