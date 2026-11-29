"""Matched inverse-only training and full-split reconstruction reports."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import ROOT
from .model import CapacityInverse
from .metrics import strata_masks, reconstruction_metrics
from physical_prior.collection import atomic_json
from physical_prior.learning_data import LearningData
from physical_prior.physical_training import provenance, _save, load_checkpoint
from physical_prior.validation import sha256_file


def sample_indices(count, batch_size, generator):
    return torch.randint(count,(batch_size,),generator=generator)


def capacity_sources():
    paths = [*sorted((ROOT/'src').rglob('*.py')), *sorted((ROOT/'scripts').glob('*.py')),
             *sorted((ROOT/'experiments/inverse_capacity').glob('*.py'))]
    return {str(p.relative_to(ROOT)):sha256_file(p) for p in paths}


@torch.inference_mode()
def predict(model,batch):
    model.eval()
    return torch.cat([model.inverse_chunk(batch['state'][i:i+1024],batch['effect'][i:i+1024]).cpu()
                      for i in range(0,len(batch['state']),1024)]).numpy()


def train_capacity(config, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    config = deepcopy(config)
    if min(config['max_steps'],config['validation_interval'],config['batch_size']) <= 0:
        raise ValueError('positive budgets required')
    device = torch.device(config['device'])
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA unavailable')
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type != 'cpu':
        raise ValueError('CPU or CUDA required')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed'])
    data = LearningData(config['dataset'])
    data.verify_export(config['derived'])
    normalizers = json.loads((Path(config['derived'])/'normalizers_h10_d5.json').read_text())
    indices = {s:data.indices(s,10) for s in ('train','val')}
    hashes = {s:hashlib.sha256(v.tobytes()).hexdigest() for s,v in indices.items()}
    if normalizers['split'] != 'train' or normalizers['fingerprint'] != data.fingerprint or normalizers['train_indices_sha256'] != hashes['train']:
        raise ValueError('train-only normalizer identity mismatch')
    batches_np = {s:data.batch(v,10,5) for s,v in indices.items()}
    batches = {s:{k:torch.from_numpy(v).to(device) for k,v in b.items() if k in ('state','effect','actions')}
               for s,b in batches_np.items()}
    curve_ids = np.random.default_rng(0).permutation(len(indices['train']))[:4096]
    curve_train = {k:v[torch.tensor(curve_ids,device=device)] for k,v in batches['train'].items()}
    model = CapacityInverse(normalizers,config['condition'],config['width'],config['depth']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    sampler = torch.Generator().manual_seed(config['seed']+1000)
    sample_digest = hashlib.sha256()
    output.mkdir(parents=True)
    source = provenance(device)
    source['source_hashes'] = capacity_sources()
    atomic_json(output/'config.json',config)
    atomic_json(output/'provenance.json',source)
    best, best_state = {'loss':float('inf'),'step':None}, None
    began, train_seconds, eval_seconds = time.perf_counter(),0.,0.

    def checkpoint(step):
        return {'model':model.state_dict(),'normalizers':normalizers,'config':config,'step':step,
                'data_fingerprint':data.fingerprint,'indices_hashes':hashes,'provenance':source,
                'sampling_sha256':sample_digest.hexdigest()}

    def validate(step):
        nonlocal best,best_state,eval_seconds
        tick = time.perf_counter()
        val_prediction,train_prediction = predict(model,batches['val']),predict(model,curve_train)
        val_loss = float(np.mean((val_prediction-batches_np['val']['actions'])**2,dtype=np.float64))
        train_loss = float(np.mean((train_prediction-batches_np['train']['actions'][curve_ids])**2,dtype=np.float64))
        if not np.isfinite([val_loss,train_loss]).all():
            raise FloatingPointError('nonfinite reconstruction metric')
        eval_seconds += time.perf_counter()-tick
        if val_loss < best['loss']:
            best = {'loss':val_loss,'step':step,'sampling_sha256':sample_digest.hexdigest()}
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        row = {'step':step,'validation_mse':val_loss,'train_curve_mse':train_loss,
               'sampling_sha256':sample_digest.hexdigest(),
               'train_curve_windows':len(curve_ids),'training_seconds':train_seconds,
               'evaluation_seconds':eval_seconds,'wall_seconds':time.perf_counter()-began}
        with (output/'metrics.jsonl').open('a') as handle:
            handle.write(json.dumps(row,allow_nan=False)+'\n')
        _save(output/'last.pt',{**checkpoint(step),'optimizer':optimizer.state_dict(),
                               'sampler_rng':sampler.get_state(),'best':best,'best_state':best_state})
        print(json.dumps(row),flush=True)

    validate(0)
    for step in range(1,config['max_steps']+1):
        tick = time.perf_counter()
        chosen = sample_indices(len(indices['train']),config['batch_size'],sampler)
        sample_digest.update(chosen.numpy().tobytes())
        chosen = chosen.to(device)
        batch = {k:v[chosen] for k,v in batches['train'].items()}
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = (model.inverse_chunk(batch['state'],batch['effect'])-batch['actions']).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite inverse loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
        optimizer.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        train_seconds += time.perf_counter()-tick
        if step % config['validation_interval'] == 0 or step == config['max_steps']:
            validate(step)
    result = {'complete':True,'config':config,'steps':config['max_steps'],'selected_step':best['step'],
              'parameters':sum(p.numel() for p in model.parameters()),'normalizers_split':'train',
              'train_windows':len(indices['train']),'validation_windows':len(indices['val']),
              'indices_hashes':hashes,'data_fingerprint':data.fingerprint,'sampling_sha256':sample_digest.hexdigest(),
              'training_seconds':train_seconds,'curve_evaluation_seconds':eval_seconds,
              'sampled_windows':config['max_steps']*config['batch_size'],
              'peak_cuda_bytes':torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
              'curve_train_indices_hash':hashlib.sha256(curve_ids.tobytes()).hexdigest(),
              'source_hashes':source['source_hashes']}
    groups = {s:np.asarray([data.episodes[o].entry['lineage_id'] for o,_ in ids]) for s,ids in indices.items()}
    for role in ('last','best'):
        if role == 'best':
            model.load_state_dict(best_state)
            _save(output/'best.pt',{**checkpoint(best['step']),'selected_for':'inverse_validation',
                                    'sampling_sha256':best['sampling_sha256']})
        result[role] = {}
        for split in ('train','val'):
            prediction = predict(model,batches[split])
            result[role][split] = reconstruction_metrics(prediction,batches_np[split]['actions'],groups[split],strata_masks(batches_np[split]))
            np.savez_compressed(output/f'{role}_{split}_errors.npz',
                window_mse=np.mean((prediction-batches_np[split]['actions'])**2,axis=(1,2)),
                groups=groups[split],indices=indices[split])
    mean_action = batches_np['train']['actions'].mean(0,keepdims=True)
    target = batches_np['val']['actions']
    result['references'] = {name:reconstruction_metrics(np.broadcast_to(value,target.shape),target,groups['val'],strata_masks(batches_np['val']))
                            for name,value in [('zero',np.zeros((1,10,3))),('train_mean',mean_action)]}
    result['wall_seconds'] = time.perf_counter()-began
    result['artifact_hashes'] = {p.name:sha256_file(p) for p in output.iterdir() if p.is_file()}
    atomic_json(output/'summary.json',result)
    return result


def load_inverse(path):
    saved = load_checkpoint(path)
    c = saved['config']
    model = CapacityInverse(saved['normalizers'],c['condition'],c['width'],c['depth'])
    model.load_state_dict(saved['model'])
    return model.eval(),saved


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    train_capacity(json.loads(args.config.read_text()),args.output)
