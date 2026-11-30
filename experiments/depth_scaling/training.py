"""Train-only normalization, validation-selected checkpoints and patience stopping."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from .data import source_assets,verify_assets,manifest,normalizers,load_split,atomic_json,digest
from experiments.depth_complexity.training import DepthInverse


class EarlyStopping:
    def __init__(self,patience=10,min_delta=1e-4,min_steps=1000):
        if patience<1 or min_delta<0 or min_steps<0:
            raise ValueError('invalid early stopping settings')
        self.patience=patience;self.min_delta=min_delta;self.min_steps=min_steps
        self.best=float('inf');self.best_step=None;self.anchor=float('inf');self.bad=0

    def update(self,value,step):
        if not np.isfinite(value):raise ValueError('nonfinite validation error')
        if value<self.best:self.best=value;self.best_step=step
        if value<self.anchor and self.anchor-value>=self.min_delta:self.anchor=value;self.bad=0
        else:self.bad+=1
        return self.bad>=self.patience and step>=self.min_steps


def resolve_config(config):
    n=config['train_count'];steps_per_epoch=math.ceil(n/256)
    value={'width':256,'batch_size':256,'learning_rate':3e-4,'weight_decay':0.,'gradient_clip':1.,
           'patience':10,'min_delta':1e-4,'min_steps':1000,'device':'cpu',
           'evaluation_interval':max(100,steps_per_epoch),'max_steps':max(20000,200*steps_per_epoch),**config}
    for key in ('train_count','depth','width','batch_size','max_steps','evaluation_interval','patience','min_steps','seed'):
        if type(value.get(key)) is not int or value[key]<(0 if key in ('seed','min_steps') else 1):
            raise ValueError(f'invalid {key}')
    for key in ('learning_rate','gradient_clip','weight_decay','min_delta'):
        if not np.isfinite(value[key]) or value[key]<(0 if key in ('weight_decay','min_delta') else 1e-12):
            raise ValueError(f'invalid {key}')
    value['dataset']=str(Path(value['dataset']).resolve())
    return value


def tensors(arrays,device):
    return {key:torch.as_tensor(value,dtype=torch.float32 if key in ('inputs','actions') else torch.int64,device=device)
            for key,value in arrays.items()}


@torch.no_grad()
def score(model,batch,batch_size=1024,return_rows=False):
    model.eval();rows=[]
    for start in range(0,len(batch['actions']),batch_size):
        prediction=model(batch['inputs'][start:start+batch_size])
        error=(prediction-batch['actions'][start:start+batch_size]).double()
        nmse=(error/model.action_scale.double()).square().mean((1,2))
        rows.append(torch.stack((nmse,error.square().mean((1,2)),error.abs().mean((1,2))),dim=-1).cpu().numpy())
    per_window=np.concatenate(rows)
    if not np.isfinite(per_window).all():raise ValueError('nonfinite evaluation')
    def metrics(values):
        means=values.mean(0)
        return {'count':len(values),'nmse':float(means[0]),'mse':float(means[1]),'mae':float(means[2]),
                'rmse_rad_s':float(np.sqrt(means[1])*1.5)}
    result=metrics(per_window);strata=batch['strata'].cpu().numpy()
    result['strata']={str(s):metrics(per_window[strata==s]) for s in sorted(set(strata))}
    return (result,per_window) if return_rows else result


def train(config,output):
    config=resolve_config(config);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'config.json',config);sources=source_assets();verify_assets(sources)
    root=Path(config['dataset']);meta=manifest(root);norm=normalizers(root)
    if meta['group']!=config['group'] or config['train_count'] not in meta['config']['sizes']:
        raise ValueError('dataset identity/count mismatch')
    data={split:load_split(root,split,config['train_count'] if split=='train' else None) for split in ('train','validation')}
    torch.set_num_threads(1);os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.manual_seed(config['seed']);torch.use_deterministic_algorithms(True)
    device=torch.device(config['device'])
    if device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        torch.cuda.manual_seed_all(config['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=DepthInverse(norm,meta['action_dim'],config['depth'],config['width']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    batches={k:tensors(v,device) for k,v in data.items()}
    stopper=EarlyStopping(config['patience'],config['min_delta'],config['min_steps'])
    rng=np.random.default_rng(config['seed']);sampler=hashlib.sha256();started=time.time();records=[];stopped=False
    dataset_hash=digest(root/'manifest.json')
    def checkpoint(step,role):
        return {'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                'normalizers':norm,'config':config,'step':step,'selection':role,'source_hashes':sources,
                'dataset_hash':dataset_hash,'sampler_hash':sampler.hexdigest()}
    with (output/'metrics.jsonl').open('x') as stream:
        for step in range(config['max_steps']+1):
            if step%config['evaluation_interval']==0 or step==config['max_steps']:
                row={'step':step,'seconds':time.time()-started,'sampler_hash':sampler.hexdigest(),
                     **{split:score(model,batch) for split,batch in batches.items()}}
                previous_best=stopper.best;stopped=stopper.update(row['validation']['nmse'],step)
                if row['validation']['nmse']<previous_best:
                    torch.save(checkpoint(step,'minimum_validation_nmse'),output/'best_validation.pt')
                row['patience_count']=stopper.bad
                stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();records.append(row)
                print(json.dumps({'step':step,'train_nmse':row['train']['nmse'],
                                  'validation_nmse':row['validation']['nmse'],'patience_count':stopper.bad}),flush=True)
                if stopped:break
            if step==config['max_steps']:break
            indices=rng.integers(0,config['train_count'],config['batch_size'],dtype=np.int64)
            sampler.update(indices.tobytes());idx=torch.as_tensor(indices,device=device)
            model.train();optimizer.zero_grad(set_to_none=True)
            loss=((model(batches['train']['inputs'][idx])-batches['train']['actions'][idx])/model.action_scale).square().mean()
            if not bool(torch.isfinite(loss)):raise ValueError('nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
    torch.save(checkpoint(step,'terminal_training_state'),output/'last.pt')
    last={split:score(model,batch) for split,batch in batches.items()}
    selected=torch.load(output/'best_validation.pt',weights_only=False,map_location='cpu')
    model.load_state_dict(selected['state_dict'])
    best={split:score(model,batch) for split,batch in batches.items()}
    verify_assets(sources)
    if digest(root/'manifest.json')!=dataset_hash:raise ValueError('dataset changed during training')
    result={'config':config,'completed_steps':step,'best_step':stopper.best_step,'selection':'minimum_validation_nmse',
            'stop_reason':'budget' if step==config['max_steps'] else 'early_stopping','best':best,'last':last,'normalizers':norm,
            'normalization_count':meta['normalization_count'],'dataset_hash':dataset_hash,'source_hashes':sources,
            'sampler_hash':sampler.hexdigest(),'sample_exposures':step*config['batch_size'],
            'effective_epochs':step*config['batch_size']/config['train_count'],'parameter_count':sum(p.numel() for p in model.parameters()),
            'training_seconds':time.time()-started,'versions':{'torch':torch.__version__,'numpy':np.__version__},
            'train_ids_hash':hashlib.sha256(data['train']['episode_ids'].tobytes()).hexdigest(),
            'validation_ids_hash':hashlib.sha256(data['validation']['episode_ids'].tobytes()).hexdigest()}
    result['artifacts']={name:digest(output/name) for name in ('config.json','metrics.jsonl','best_validation.pt','last.pt')}
    atomic_json(output/'training_summary.json',result)
    return result


def load_for_scoring(checkpoint_path,dataset,split,device):
    checkpoint=torch.load(checkpoint_path,weights_only=False,map_location='cpu')
    meta=manifest(dataset);config=checkpoint['config']
    if checkpoint['dataset_hash']!=digest(Path(dataset)/'manifest.json') or checkpoint['normalizers']!=normalizers(dataset):
        raise ValueError('checkpoint/data normalization mismatch')
    model=DepthInverse(checkpoint['normalizers'],meta['action_dim'],config['depth'],config['width']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    batch=load_split(dataset,split,config['train_count'] if split=='train' else None)
    return model,tensors(batch,device)


def validate_training(path,expected,sources):
    path=Path(path);s=json.loads((path/'training_summary.json').read_text());config=resolve_config(expected)
    if s['config']!=config or json.loads((path/'config.json').read_text())!=config or s['source_hashes']!=sources:
        raise ValueError('training identity mismatch')
    if set(s['artifacts'])!={'config.json','metrics.jsonl','best_validation.pt','last.pt'}:
        raise ValueError('incomplete training artifacts')
    verify_assets(sources);verify_assets({str(path/k):v for k,v in s['artifacts'].items()})
    if s['dataset_hash']!=digest(Path(config['dataset'])/'manifest.json') or s['normalizers']!=normalizers(config['dataset']):
        raise ValueError('training data/normalizers changed')
    records=[json.loads(x) for x in (path/'metrics.jsonl').read_text().splitlines()]
    done=s['completed_steps']
    if not 0<=done<=config['max_steps']:
        raise ValueError('invalid completed steps')
    expected_steps=sorted(set(range(0,done+1,config['evaluation_interval']))|{done})
    if [x['step'] for x in records]!=expected_steps or any('test' in row for row in records):
        raise ValueError('validation schedule or test leakage')
    stopper=EarlyStopping(config['patience'],config['min_delta'],config['min_steps'])
    for row in records:
        stopped=stopper.update(row['validation']['nmse'],row['step'])
        if stopped and row['step']!=done:raise ValueError('training continued beyond early stop')
    if s['stop_reason']!=('budget' if done==config['max_steps'] else 'early_stopping') or (not stopped and done!=config['max_steps']):
        raise ValueError('invalid stopping reason')
    if s['best_step']!=stopper.best_step or s['selection']!='minimum_validation_nmse' or abs(s['best']['validation']['nmse']-stopper.best)>1e-6:
        raise ValueError('validation-best checkpoint selection mismatch')
    for filename,role,step in [('best_validation.pt','minimum_validation_nmse',s['best_step']),('last.pt','terminal_training_state',done)]:
        checkpoint=torch.load(path/filename,weights_only=False,map_location='cpu')
        if checkpoint['config']!=config or checkpoint['step']!=step or checkpoint['selection']!=role or checkpoint['source_hashes']!=sources:
            raise ValueError('checkpoint identity mismatch')
        if checkpoint['dataset_hash']!=s['dataset_hash'] or checkpoint['normalizers']!=s['normalizers']:
            raise ValueError('checkpoint dataset mismatch')
    rng=np.random.default_rng(config['seed']);hasher=hashlib.sha256()
    for _ in range(done):hasher.update(rng.integers(0,config['train_count'],config['batch_size'],dtype=np.int64).tobytes())
    if hasher.hexdigest()!=s['sampler_hash'] or records[-1]['sampler_hash']!=s['sampler_hash']:
        raise ValueError('sampling stream mismatch')
    if 'test' in s or s['sample_exposures']!=done*config['batch_size']:
        raise ValueError('test leakage or exposure mismatch')
    return s


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();train(json.loads(args.config.read_text()),args.output)
