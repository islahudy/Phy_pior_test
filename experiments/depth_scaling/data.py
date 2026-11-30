"""Balanced immutable shards with nested training prefixes and fresh holdouts."""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from . import ROOT,GROUPS,SIZES
from experiments.depth_complexity.data import atomic_json,digest,sample_window
from experiments.depth_complexity.environment import ComplexityEnv


def source_assets():
    paths=[*Path(__file__).parent.glob('*.py'),* (ROOT/'experiments/depth_complexity').glob('*.py'),
           ROOT/'src/physical_prior/planar_push.xml',ROOT/'docs/superpowers/specs/2026-11-30-depth-scaling.md']
    return {str(p.resolve()):digest(p) for p in sorted(paths)}


def verify_assets(assets):
    for path,value in assets.items():
        if not Path(path).is_file() or digest(path)!=value:
            raise ValueError(f'asset hash mismatch: {path}')


def episode_id(namespace,group,split,attempt):
    if not (0<=namespace<2**27 and 0<=group<16 and 0<=split<4 and 0<=attempt<2**30):
        raise ValueError('episode namespace field out of range')
    return (namespace<<36)|(group<<32)|(split<<30)|attempt


def data_config(group):
    return {'group':group,'sizes':list(SIZES),'validation_count':4096,'test_count':8192,
            'shard_size':1024,'namespace':20261201}


def fit_normalizers(batch):
    x=batch['inputs'].astype(np.float64); actions=batch['actions'].astype(np.float64)
    mean=x.mean(0); scale=x.std(0); scale[scale<1e-6]=1.
    amean=actions.mean((0,1));ascale=actions.std((0,1))
    if not all(np.isfinite(v).all() for v in (mean,scale,amean,ascale)) or (ascale<1e-3).any():
        raise ValueError('nonfinite or constant normalization data')
    return dict(input_mean=mean.tolist(),input_scale=scale.tolist(),action_mean=amean.tolist(),action_scale=ascale.tolist())


def collect_group(config,output):
    config=dict(config);group=config['group'];sizes=config['sizes'];shard_size=config['shard_size']
    if group not in GROUPS or sorted(set(sizes))!=sizes or len(sizes)!=3:
        raise ValueError('three increasing sizes and known group required')
    if any(type(n) is not int or n<4 or n%4 for n in [*sizes,config['validation_count'],config['test_count'],shard_size]):
        raise ValueError('all counts must be positive multiples of four')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    env=ComplexityEnv(group);(output/'model.xml').write_text(env.xml)
    manifest={'config':config,'group':group,'created_at':time.time(),'source_hashes':source_assets(),
              'versions':{'numpy':np.__version__,'mujoco':mujoco.__version__},'splits':{},'replay_max_error':0.,
              'action_dim':env.model.nu,'state_dim':len(env.observation()),'normalization_count':sizes[0]}
    pattern=(0,0,1,2) if group=='S3' else (0,0,1,1)
    for split_index,(split,count) in enumerate([('train',sizes[-1]),('validation',config['validation_count']),('test',config['test_count'])]):
        samples=[];shards=[];accepted=0;attempts=0;rejected=0
        while accepted<count:
            target=pattern[accepted%4];mode={0:'free',1:'contact',2:'multi'}[target]
            seed=episode_id(config['namespace'],GROUPS.index(group),split_index,attempts);attempts+=1
            if attempts>count*150:
                raise RuntimeError(f'{group}/{split}: could not meet contact quota')
            sample=sample_window(env,seed,mode)
            if sample is None or int(sample['strata'])!=target:
                rejected+=1;continue
            sample['inputs']=np.r_[sample['states'][0],sample['effect']]
            samples.append(sample);accepted+=1
            if len(samples)==shard_size or accepted==count:
                arrays={key:np.stack([row[key] for row in samples]) for key in samples[0]}
                replay_error=0.
                for index in sorted({0,len(samples)-1}):
                    env.restore(arrays['initial'][index])
                    replay=np.stack([env.observation(),*[env.step(action)['state'] for action in arrays['actions'][index]]])
                    replay_error=max(replay_error,float(np.abs(replay-arrays['states'][index]).max()))
                if replay_error>1e-9:
                    raise ValueError(f'exact replay failed: {replay_error}')
                filename=f'{split}_{len(shards):04d}.npz';path=output/filename
                np.savez_compressed(path,**arrays)
                strata={str(s):int((arrays['strata']==s).sum()) for s in sorted(set(pattern))}
                shards.append({'path':filename,'count':len(samples),'sha256':digest(path),'strata':strata,
                               'replay_max_error':replay_error,'minimum_link_clearance':float(arrays['minimum_link_clearance'].min())})
                manifest['replay_max_error']=max(manifest['replay_max_error'],replay_error)
                samples=[]
                progress={'group':group,'split':split,'accepted':accepted,'target':count,'attempts':attempts,'rejected':rejected}
                atomic_json(output/'collection_progress.json',progress);print(json.dumps(progress),flush=True)
        manifest['splits'][split]={'count':count,'attempts':attempts,'rejected':rejected,'shards':shards}
    core=_read_split(output,manifest,'train',sizes[0])
    atomic_json(output/'normalizers.json',fit_normalizers(core))
    manifest.update(normalizers_hash=digest(output/'normalizers.json'),model_hash=digest(output/'model.xml'),
                    finished_at=time.time(),input_dim=core['inputs'].shape[-1])
    verify_assets(manifest['source_hashes'])
    atomic_json(output/'manifest.json',manifest)
    return manifest


def manifest(root):
    root=Path(root);value=json.loads((root/'manifest.json').read_text())
    verify_assets({str(root/'model.xml'):value['model_hash'],str(root/'normalizers.json'):value['normalizers_hash']})
    return value


def normalizers(root):
    manifest(root)
    return json.loads((Path(root)/'normalizers.json').read_text())


def _read_split(root,metadata,split,n=None):
    root=Path(root);description=metadata['splits'][split]
    n=description['count'] if n is None else n
    if type(n) is not int or not 0<n<=description['count']:
        raise ValueError('invalid split sample count')
    chunks=[];remaining=n
    for shard in description['shards']:
        path=root/shard['path']
        if path.parent!=root or digest(path)!=shard['sha256']:
            raise ValueError('shard path/hash mismatch')
        with np.load(path,allow_pickle=False) as archive:
            piece={key:archive[key][:remaining] for key in ('inputs','actions','strata','episode_ids')}
        if len(piece['actions'])!=min(remaining,shard['count']):
            raise ValueError('shard count mismatch')
        chunks.append(piece);remaining-=len(piece['actions'])
        if remaining==0:break
    if remaining:raise ValueError('incomplete split')
    arrays={key:np.concatenate([piece[key] for piece in chunks]) for key in chunks[0]}
    if len(np.unique(arrays['episode_ids']))!=n or not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError('nonfinite data or duplicate episodes')
    return arrays


def load_split(root,split,n=None):
    if split not in ('train','validation'):
        raise ValueError('test must only be accessed by final evaluation')
    return _read_split(Path(root),manifest(root),split,n)


def load_test(root):
    return _read_split(Path(root),manifest(root),'test')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();collect_group(json.loads(args.config.read_text()),args.output)
