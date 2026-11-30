"""Fixed-width inverse fits; train selection is separate from held-out evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn

from . import DEPTHS, GROUPS, ROOT
from .data import atomic_json, digest, load_dataset

DEFAULTS = {'width':256,'max_steps':20000,'evaluation_interval':250,'batch_size':256,
            'learning_rate':3e-4,'weight_decay':0.,'gradient_clip':1.,'device':'cpu'}


def source_assets():
    paths = [*Path(__file__).parent.glob('*.py'),
             ROOT/'src/physical_prior/planar_push.xml',
             ROOT/'docs/superpowers/specs/2026-11-30-depth-complexity.md']
    return {str(p.resolve()):digest(p) for p in sorted(paths)}


def verify_assets(assets):
    for path, expected in assets.items():
        if not Path(path).is_file() or digest(path)!=expected:
            raise ValueError(f'artifact hash mismatch: {path}')


def inputs(batch):
    return np.concatenate((batch['states'][:,0],batch['effect']),axis=-1).astype(np.float32)


def fit_normalizers(train):
    x=inputs(train)
    mean=x.mean(axis=0,dtype=np.float64); scale=x.std(axis=0,dtype=np.float64)
    scale[scale<1e-6]=1.
    actions=train['actions']
    action_mean=actions.mean(axis=(0,1),dtype=np.float64)
    action_scale=actions.std(axis=(0,1),dtype=np.float64)
    if not all(np.isfinite(v).all() for v in (mean,scale,action_mean,action_scale)):
        raise ValueError('nonfinite training data')
    if (action_scale<1e-3).any():
        raise ValueError('constant or nearly constant action dimension')
    return {'input_mean':mean.tolist(),'input_scale':scale.tolist(),
            'action_mean':action_mean.tolist(),'action_scale':action_scale.tolist()}


class DepthInverse(nn.Module):
    def __init__(self, normalizers, action_dim, depth, width=256):
        super().__init__()
        if depth<1 or width<1 or action_dim<1:
            raise ValueError('positive depth, width and action dimension required')
        self.action_dim=action_dim
        for key,value in normalizers.items():
            self.register_buffer(key,torch.tensor(value,dtype=torch.float32))
        layers=[]; dimension=len(normalizers['input_mean'])
        for _ in range(depth):
            layers.extend((nn.Linear(dimension,width),nn.SiLU())); dimension=width
        self.net=nn.Sequential(*layers,nn.Linear(width,10*action_dim),nn.Tanh())

    def forward(self,x):
        return self.net((x-self.input_mean)/self.input_scale).reshape(-1,10,self.action_dim)


def errors(prediction, target, scale):
    difference=(prediction-target).double()
    squared=difference.square(); normalized=squared/scale.double().square()
    return {'nmse':float(normalized.mean()),'mse':float(squared.mean()),
            'mae':float(difference.abs().mean()),'rmse_rad_s':float(squared.mean().sqrt()*1.5),
            'nmse_per_action':normalized.mean((0,1)).cpu().tolist(),
            'nmse_per_step':normalized.mean((0,2)).cpu().tolist()}


@torch.no_grad()
def evaluate(model,batch):
    model.eval()
    prediction=model(batch['x'])
    metrics=errors(prediction,batch['actions'],model.action_scale)
    metrics['strata']={}
    for stratum in (0,1,2):
        selected=batch['strata']==stratum
        if bool(selected.any()):
            metrics['strata'][str(stratum)]={'count':int(selected.sum()),
                **errors(prediction[selected],batch['actions'][selected],model.action_scale)}
    return metrics


def resolved_config(config):
    value={**DEFAULTS,**config}
    for key in ('width','depth','seed','max_steps','evaluation_interval','batch_size'):
        if type(value.get(key)) is not int or value[key] < (0 if key=='seed' else 1):
            raise ValueError(f'invalid {key}')
    for key in ('learning_rate','gradient_clip'):
        if not np.isfinite(value[key]) or value[key]<=0:
            raise ValueError(f'invalid {key}')
    if not np.isfinite(value['weight_decay']) or value['weight_decay']<0:
        raise ValueError('invalid weight decay')
    if value['group'] not in GROUPS:
        raise ValueError('unknown group')
    value['dataset']=str(Path(value['dataset']).resolve())
    return value


def train(config,output):
    config=resolved_config(config)
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'config.json',config)
    assets=source_assets(); verify_assets(assets)
    data,manifest=load_dataset(config['dataset'])
    if manifest['group']!=config['group']:
        raise ValueError('dataset group mismatch')
    normalizers=fit_normalizers(data['train'])
    torch.set_num_threads(1)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.manual_seed(config['seed']); np.random.seed(config['seed'])
    torch.use_deterministic_algorithms(True)
    if config['device'].startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('requested CUDA is unavailable')
        torch.cuda.manual_seed_all(config['seed'])
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    device=torch.device(config['device'])
    model=DepthInverse(normalizers,manifest['action_dim'],config['depth'],config['width']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    def tensor_batch(batch):
        return {'x':torch.tensor(inputs(batch),device=device),'actions':torch.tensor(batch['actions'],dtype=torch.float32,device=device),
                'strata':torch.tensor(batch['strata'],device=device)}
    batches={split:tensor_batch(data[split]) for split in ('train','validation')}
    rng=np.random.default_rng(config['seed']); sampler=hashlib.sha256()
    best=float('inf'); records=[]; started=time.time()
    def checkpoint(step,selection):
        return {'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                'normalizers':normalizers,'config':config,'step':step,'selection':selection,
                'dataset_hash':digest(Path(config['dataset'])/'manifest.json'),'source_hashes':assets}
    with (output/'metrics.jsonl').open('x') as stream:
        for step in range(config['max_steps']+1):
            if step%config['evaluation_interval']==0 or step==config['max_steps']:
                row={'step':step,'elapsed_seconds':time.time()-started,
                     **{split:evaluate(model,batches[split]) for split in batches}}
                if not all(np.isfinite(row[s]['nmse']) for s in batches):
                    raise ValueError('nonfinite evaluation')
                stream.write(json.dumps(row,allow_nan=False)+'\n'); stream.flush(); records.append(row)
                if row['train']['nmse']<best:
                    best=row['train']['nmse']; best_step=step
                    torch.save(checkpoint(step,'minimum_full_train_nmse'),output/'best_fit.pt')
                if step%1000==0 or step==config['max_steps']:
                    print(json.dumps({'step':step,'train_nmse':row['train']['nmse'],
                                     'validation_nmse':row['validation']['nmse']}),flush=True)
            if step==config['max_steps']:
                break
            indices=rng.integers(0,len(data['train']['actions']),config['batch_size'],dtype=np.int64)
            sampler.update(indices.tobytes()); idx=torch.as_tensor(indices,device=device)
            model.train(); optimizer.zero_grad(set_to_none=True)
            error=(model(batches['train']['x'][idx])-batches['train']['actions'][idx])/model.action_scale
            loss=error.square().mean()
            if not bool(torch.isfinite(loss)):
                raise ValueError('nonfinite training loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
    torch.save(checkpoint(config['max_steps'],'terminal_training_state'),output/'last.pt')
    # Test is materialized and scored only after all training/selection is finished.
    batches['test']=tensor_batch(data['test'])
    last={split:evaluate(model,batch) for split,batch in batches.items()}
    best_checkpoint=torch.load(output/'best_fit.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(best_checkpoint['state_dict'])
    selected={split:evaluate(model,batch) for split,batch in batches.items()}
    baselines={split:errors(model.action_mean.expand_as(batch['actions']),batch['actions'],model.action_scale)
               for split,batch in batches.items()}
    tail=next(r for r in records if r['step']>=int(config['max_steps']*.9))
    tail_improvement=(tail['train']['nmse']-last['train']['nmse'])/max(tail['train']['nmse'],1e-12)
    verify_assets(assets)
    summary={'config':config,'completed_steps':config['max_steps'],'best_step':best_step,
             'best':selected,'last':last,'baselines':baselines,'normalizers':normalizers,
             'parameter_count':sum(p.numel() for p in model.parameters()),'sampler_hash':sampler.hexdigest(),
             'dataset_hash':digest(Path(config['dataset'])/'manifest.json'),'source_hashes':assets,
             'tail_train_relative_improvement':tail_improvement,'still_improving':tail_improvement>.02,
             'elapsed_seconds':time.time()-started,'selection':'minimum_full_train_nmse',
             'versions':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__},
             'device':str(device),'gpu_name':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
             'peak_cuda_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0}
    summary['artifact_hashes']={name:digest(output/name) for name in ('config.json','metrics.jsonl','best_fit.pt','last.pt')}
    atomic_json(output/'summary.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); train(json.loads(args.config.read_text()),args.output)
