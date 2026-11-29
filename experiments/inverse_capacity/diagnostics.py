"""Fixed paired simulator diagnostics for predeclared capacity anchors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .training import load_inverse, capacity_sources
from physical_prior.collection import atomic_json
from physical_prior.learning_data import LearningData
from physical_prior.physical_p2 import ReplayPool, execute_chunk, reference_strata, sample_strata, execution_rows, summarize_execution
from physical_prior.validation import sha256_file


def representative(job):
    return job['depth'] == 3 and job['width'] in (64,256,1024)


def replay_gate(initial, future, observed, lengths, invalid):
    target=np.concatenate((initial[:,None],future),axis=1)
    finite=bool(np.isfinite(observed).all())
    error=float(np.max(np.abs(observed-target))) if finite else None
    complete=bool(np.all(np.asarray(lengths)==10))
    return {'passed':bool(finite and complete and not np.any(invalid) and error<1e-6),
            'max_state_error':error,'complete':complete,'tolerance':1e-6}


def evaluate_capacity(checkpoint, output):
    output=Path(output)
    if output.exists():
        raise FileExistsError(output)
    model,saved=load_inverse(checkpoint)
    if saved['selected_for'] != 'inverse_validation' or saved['provenance']['source_hashes'] != capacity_sources():
        raise ValueError('capacity checkpoint role/source mismatch')
    torch.set_num_threads(1)
    data=LearningData(saved['config']['dataset'])
    data.verify_export(saved['config']['derived'])
    if data.fingerprint != saved['data_fingerprint']:
        raise ValueError('capacity diagnostic data mismatch')
    indices=data.indices('val',10)
    batch=data.batch(indices,10,5)
    chosen=sample_strata(reference_strata(batch),100,0)
    indices=indices[chosen]
    batch={k:v[chosen] for k,v in batch.items()}
    groups=[data.episodes[o].entry['lineage_id'] for o,_ in indices]
    with torch.inference_mode():
        inverse=model.inverse_chunk(torch.from_numpy(batch['state']),torch.from_numpy(batch['effect'])).numpy()
    pool=ReplayPool(data)
    report={'checkpoint_hash':sha256_file(checkpoint),'data_fingerprint':data.fingerprint,
            'indices_hash':hashlib.sha256(indices.tobytes()).hexdigest(),
            'source_hashes':capacity_sources(),'sampling':'fixed validation seed0 max100 per stratum',
            'oracle':True,'scope':'achieved local effect, no downstream task claim','metrics':{}}
    traces={'indices':indices,'desired_effect':batch['effect']}
    try:
        for name,commands in [('replay',batch['actions']),('zero',np.zeros_like(inverse)),('inverse',inverse)]:
            states,invalid,lengths=[],[],[]
            for (ordinal,start),action in zip(indices,commands):
                pool.env.restore_state(pool.snapshot(ordinal,start))
                trace,bad,length=execute_chunk(pool.env,action)
                states.append(trace)
                invalid.append(bad)
                lengths.append(length)
            states=np.asarray(states)
            if name=='replay':
                report['replay_gate']=replay_gate(batch['state'],batch['future'],states,lengths,invalid)
            rows=execution_rows(batch['state'],batch['future'][:,-1],states[:,-1],commands,batch['actions'],
                np.asarray(saved['normalizers']['effect']['scale']),5,groups,reference_strata(batch),invalid,lengths)
            report['metrics'][name]=summarize_execution(rows)
            traces.update({f'{name}_states':states,f'{name}_actions':commands,f'{name}_lengths':lengths,
                           f'{name}_invalid':invalid})
    finally:
        pool.close()
    output.mkdir(parents=True)
    np.savez_compressed(output/'trajectories.npz',**traces)
    report['trajectories_hash']=sha256_file(output/'trajectories.npz')
    atomic_json(output/'summary.json',report)
    if not report['replay_gate']['passed']:
        raise ValueError('capacity recorded-action replay failed; diagnostic retained')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    evaluate_capacity(a.checkpoint,a.output)
