"""Independent reset windows, balanced contact strata and immutable artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import mujoco

from .environment import ComplexityEnv


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def episode_streams(seed):
    reset,control=np.random.SeedSequence(seed).spawn(2)
    return int(reset.generate_state(1,dtype=np.uint64)[0]),np.random.default_rng(control)


def sample_window(env, seed, mode):
    reset_seed,rng=episode_streams(seed)
    env.reset(reset_seed,mode)
    previous = rng.uniform(-.4,.4,env.model.nu)
    noise = rng.uniform(-.5,.5,env.model.nu)
    for _ in range(3):
        action = env.explore_action(rng,mode,previous,noise)
        result = env.step(action); previous = result['applied']
        if not result['valid']:
            return None
    initial = env.save(); world = env.world()
    states, actions = [env.observation()], []
    contacts = np.zeros(len(env.bodies),bool); pair = False
    positions = [world['positions']]; eef = [world['eef']]
    clearance=env.link_clearance()
    for _ in range(10):
        action = env.explore_action(rng,mode,previous,noise)
        result = env.step(action); previous = result['applied']
        if not result['valid']:
            return None
        states.append(result['state']); actions.append(result['applied'])
        contacts |= result['contact']; pair |= result['pair_contact']
        clearance=min(clearance,result['link_clearance'])
        w = env.world(); positions.append(w['positions']); eef.append(w['eef'])
    motion = np.linalg.norm(w['positions']-world['positions'],axis=1)
    stratum = 0 if not contacts.any() else (2 if len(env.bodies)==2 and pair and (motion>=.001).all() else 1)
    if contacts.any() and motion.max()<.001:
        return None
    return {'states':np.asarray(states),'actions':np.asarray(actions),
            'effect':env.effect(world,w),'initial':initial,'motion':motion,
            'contact':contacts,'pair_contact':np.asarray(pair),'strata':np.asarray(stratum),
            'object_positions':np.asarray(positions),'eef_positions':np.asarray(eef),
            'minimum_link_clearance':np.asarray(clearance),
            'episode_ids':np.asarray(seed,dtype=np.int64)}


def collect_dataset(group, root, counts=None, seed=20261130):
    counts = counts or {'train':1024,'validation':256,'test':512}
    if set(counts)!= {'train','validation','test'} or any(n<4 or n%4 for n in counts.values()):
        raise ValueError('three splits with positive multiples of four required')
    root = Path(root); root.mkdir(parents=True,exist_ok=False)
    env = ComplexityEnv(group)
    (root/'model.xml').write_text(env.xml)
    metadata = {'group':group,'seed':seed,'counts':counts,'horizon':10,'action_dim':env.model.nu,
                'state_dim':len(env.observation()),'created_at':time.time(),'splits':{},
                'physics':{'mass':.2,'friction':.6,'control_dt':.05,'speed_limit':1.5},
                'versions':{'mujoco':mujoco.__version__,'numpy':np.__version__},
                'generator_hashes':{str(p):digest(p) for p in (Path(__file__),Path(__file__).with_name('environment.py'))},
                'sampling':'independent reset; 3 warmup; 10 controls; balanced rejection sampling'}
    replay_max = 0.
    for split_index, split in enumerate(('train','validation','test')):
        n = counts[split]
        quotas = {0:n//2,1:n//4,2:n//4} if group=='S3' else {0:n//2,1:n//2}
        samples=[]; attempts=0; accepted={s:0 for s in quotas}
        while sum(accepted.values()) < n:
            target = next(s for s in quotas if accepted[s]<quotas[s])
            mode = {0:'free',1:'contact',2:'multi'}[target]
            episode_seed = seed*10000000 + split_index*1000000+attempts
            attempts += 1
            if attempts > n*150:
                raise RuntimeError(f'{group}/{split}: contact quota unreachable: {accepted}/{quotas}')
            window = sample_window(env,episode_seed,mode)
            if window is None or int(window['strata']) != target:
                continue
            accepted[target] += 1; samples.append(window)
            if len(samples)%128==0:
                print(json.dumps({'group':group,'split':split,'accepted':len(samples),'attempts':attempts}),flush=True)
        order = np.random.default_rng(seed+split_index).permutation(n)
        arrays = {key:np.stack([samples[i][key] for i in order]) for key in samples[0]}
        for index in range(min(16,n)):
            env.restore(arrays['initial'][index])
            replay = np.stack([env.observation(),*[env.step(a)['state'] for a in arrays['actions'][index]]])
            replay_max = max(replay_max,float(np.max(np.abs(replay-arrays['states'][index]))))
        if replay_max>1e-9:
            raise ValueError(f'exact replay failed: {replay_max}')
        path=root/f'{split}.npz'; np.savez_compressed(path,**arrays)
        metadata['splits'][split]={'count':n,'attempts':attempts,'strata':accepted,'sha256':digest(path),
                'minimum_link_clearance':float(arrays['minimum_link_clearance'].min()),
                'eef_axis_range':np.ptp(arrays['eef_positions'],axis=1).mean(axis=0).tolist(),
                'object_axis_range':np.ptp(arrays['object_positions'],axis=1).mean(axis=(0,1)).tolist()}
    metadata.update(replay_max_error=replay_max,model_hash=digest(root/'model.xml'),
                    effect_dim=len(samples[0]['effect']),finished_at=time.time())
    if group=='S4' and metadata['splits']['train']['eef_axis_range'][2] <= 1e-4:
        raise ValueError('spatial dataset has no real vertical motion')
    atomic_json(root/'manifest.json',metadata)
    return metadata


def load_dataset(root):
    root=Path(root); metadata=json.loads((root/'manifest.json').read_text())
    if digest(root/'model.xml')!=metadata['model_hash']:
        raise ValueError('model hash mismatch')
    arrays={}; ids=[]
    for split in ('train','validation','test'):
        path=root/f'{split}.npz'
        if digest(path)!=metadata['splits'][split]['sha256']:
            raise ValueError('dataset hash mismatch')
        with np.load(path,allow_pickle=False) as f:
            arrays[split]={key:f[key] for key in f.files}
        if len(arrays[split]['actions'])!=metadata['counts'][split]:
            raise ValueError('dataset count mismatch')
        ids.extend(arrays[split]['episode_ids'].tolist())
    if len(ids)!=len(set(ids)):
        raise ValueError('duplicate episode across splits')
    return arrays,metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',required=True); parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(collect_dataset(args.group,args.root)),flush=True)
