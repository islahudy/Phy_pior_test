"""Independent task banks, split integrity and train-only task normalization."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from physical_prior.collection import atomic_json
from physical_prior.learning_data import LearningData
from physical_prior.physical_evaluation import effect_between
from physical_prior.physical_expert import build_expert_bank
from physical_prior.validation import sha256_file

SPLITS = ('train', 'val', 'test')


def goal_encoding(xy):
    return np.r_[xy, 0., 1., 1., 1., 0.].astype(np.float32)


def bank_batch(bank):
    arrays = bank['arrays']
    indices = np.asarray([(i, t) for i, n in enumerate(arrays['lengths'])
                          for t in range(int(n) - 9)], dtype=np.int64).reshape(-1, 2)
    if not len(indices):
        raise ValueError('bank has no complete H10 windows')
    state = np.asarray([arrays['states'][i, t] for i, t in indices], np.float32)
    future = np.asarray([arrays['states'][i, t + 10] for i, t in indices], np.float32)
    return {'state': state, 'goal': np.asarray([goal_encoding(arrays['goals'][i]) for i, _ in indices]),
            'actions': np.asarray([arrays['actions'][i, t:t + 10] for i, t in indices], np.float32),
            'effect': effect_between(state, future).astype(np.float32), 'indices': indices}


def fit_task_normalizers(batch):
    result = {}
    for name, values in (('state', batch['state'][:, :17]), ('goal', batch['goal']), ('effect', batch['effect'])):
        values = np.asarray(values, np.float64)
        if not np.isfinite(values).all() or not len(values):
            raise ValueError('nonempty finite training data required')
        # Constant goal-mask/orientation slots must not amplify small numerical noise.
        floor = 1e-3 if name != 'goal' else 1e-2
        result[name] = {'mean': values.mean(0).tolist(), 'scale': np.maximum(values.std(0), floor).tolist()}
        if name == 'effect':
            result[name].update(low=values.min(0).tolist(), high=values.max(0).tolist())
    return result


def _seeds(episodes):
    return [m['initial_snapshot']['reset_seed'] for m in episodes]


def prepare_task_data(dataset, output, counts=(10, 20, 100), seeds=(2000000, 3000000, 4000000), excluded_banks=()):
    root = Path(output)
    if root.exists():
        raise FileExistsError(root)
    if len(counts) != 3 or len(seeds) != 3 or min(counts) < 1:
        raise ValueError('three nonempty splits required')
    ranges = [set(range(s, s + n * 100)) for s, n in zip(seeds, counts)]
    if any(ranges[i] & ranges[j] for i in range(3) for j in range(i)):
        raise ValueError('split seed ranges overlap')
    source = LearningData(dataset)
    forbidden = {e.metadata['initial_snapshot']['reset_seed'] for e in source.episodes}
    excluded = {}
    for bank in excluded_banks:
        path = Path(bank) / 'episodes.json'
        forbidden.update(_seeds(json.loads(path.read_text())))
        excluded[str(path.resolve())] = sha256_file(path)
    if any(r & forbidden for r in ranges):
        raise ValueError('task reset seed ranges overlap previous data')
    root.mkdir(parents=True)
    manifest = {'dataset': str(Path(dataset).resolve()), 'source_fingerprint': source.fingerprint,
                'model_path': str((source.root / 'environment/scene.xml').resolve()),
                'model_hash': source.hashes['environment/scene.xml'], 'mujoco_version': mujoco.__version__,
                'horizon': 10, 'max_steps': 200, 'excluded_banks': excluded, 'banks': {},
                'protocol': 'L1 leftward6cm yaw0; success <=1cm for5consecutive observations by200steps',
                'selection': 'all complete trajectories retained, including expert failures'}
    for split, count, seed in zip(SPLITS, counts, seeds):
        build_expert_bank(dataset, root / split, count=count, seed=seed, max_steps=200)
        manifest['banks'][split] = {name: sha256_file(root / split / name)
                                   for name in ('summary.json', 'episodes.json', 'trajectories.npz')}
    # Only training data are used to fit common task normalizers.
    with np.load(root / 'train/trajectories.npz') as archive:
        bank = {'arrays': {k: archive[k] for k in archive.files}}
    atomic_json(root / 'normalizers.json', fit_task_normalizers(bank_batch(bank)))
    manifest['normalizers_hash'] = sha256_file(root / 'normalizers.json')
    atomic_json(root / 'manifest.json', manifest)
    TaskData(root)
    return manifest


class TaskData:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        self.fingerprint = sha256_file(self.root / 'manifest.json')
        if self.manifest['mujoco_version'] != mujoco.__version__:
            raise ValueError('task simulator version mismatch')
        if sha256_file(self.manifest['model_path']) != self.manifest['model_hash']:
            raise ValueError('task model hash mismatch')
        if sha256_file(self.root / 'normalizers.json') != self.manifest['normalizers_hash']:
            raise ValueError('task normalizers hash mismatch')
        self.normalizers = json.loads((self.root / 'normalizers.json').read_text())
        self._banks = {}
        seen = set()
        for split in SPLITS:
            for name, expected in self.manifest['banks'][split].items():
                if sha256_file(self.root / split / name) != expected:
                    raise ValueError(f'task bank hash mismatch: {split}/{name}')
            episodes = json.loads((self.root / split / 'episodes.json').read_text())
            seeds = _seeds(episodes)
            if len(set(seeds)) != len(seeds) or seen.intersection(seeds):
                raise ValueError('task actual reset seeds overlap')
            seen.update(seeds)

    def bank(self, split):
        if split not in SPLITS:
            raise ValueError('unknown task split')
        if split not in self._banks:
            root = self.root / split
            with np.load(root / 'trajectories.npz') as archive:
                arrays = {k: archive[k] for k in archive.files}
            info = json.loads((root / 'summary.json').read_text())
            episodes = json.loads((root / 'episodes.json').read_text())
            lengths = arrays['lengths']
            if (len(episodes) != len(lengths) or np.any(lengths < 0)
                    or np.any(lengths > arrays['actions'].shape[1]) or info['source_fingerprint'] != self.manifest['source_fingerprint']):
                raise ValueError('task bank schema/source mismatch')
            self._banks[split] = {'arrays': arrays, 'episodes': episodes, 'info': info}
        return self._banks[split]

    def batch(self, split):
        return bank_batch(self.bank(split))

    def indices_hash(self, split):
        return hashlib.sha256(self.batch(split)['indices'].tobytes()).hexdigest()
