"""Budgeted episode collection and deterministic lineage-safe dataset manifests."""

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import yaml

from physical_prior.dataset import EpisodeRecorder, ShardWriter, json_default, schema_definition
from physical_prior.env import PlanarPushEnv
from physical_prior.policies import BranchMotor, ContactExploration, RandomMotor


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=json_default, allow_nan=False) + '\n')
    temporary.replace(path)


def split_episodes(entries, seed):
    """Hash source lineages before writing; approximate 80/10/10 without leakage."""
    splits = {'train': [], 'val': [], 'test': []}
    for entry in entries:
        split = split_for_lineage(entry['lineage_id'], seed)
        entry['split'] = split
        splits[split].append(entry['episode_id'])
    return {key: sorted(value) for key, value in splits.items()}


def split_for_lineage(lineage, seed):
    bucket = int(hashlib.sha256(f'{seed}:{lineage}'.encode()).hexdigest()[:8], 16) / 2**32
    return 'train' if bucket < .8 else 'val' if bucket < .9 else 'test'


def code_provenance(root):
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True).strip()
    if dirty:
        raise RuntimeError('Commit current source/configuration before a reported collection run')
    return commit


def source_hashes(root):
    paths = [p for directory in ['src', 'scripts'] for p in (root / directory).rglob('*')
             if p.is_file() and p.suffix in {'.py', '.xml', '.html'}]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def collect_dataset(config_path, output, budget, *, require_clean=True, smoke_dataset=None):
    root = Path(__file__).resolve().parents[2]
    config_path, output = Path(config_path), Path(output)
    if budget <= 0:
        raise ValueError('budget must be positive')
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes)
    if not 0 <= config['collection']['d1_fraction'] <= 1:
        raise ValueError('d1_fraction must be in [0,1]')
    commit = code_provenance(root) if require_clean else 'development-uncommitted'
    sources = source_hashes(root)
    approved_smoke = None
    if budget > 1000:
        if smoke_dataset is None:
            raise ValueError('Budgets above 1000 require --smoke-dataset with passing validation and identical source/config/model')
        from physical_prior.validation import validate_dataset
        smoke_path = Path(smoke_dataset)
        smoke = json.loads((smoke_path / 'manifest.json').read_text())
        if smoke['executed_transitions'] < 1000:
            raise ValueError('Smoke dataset must contain at least 1000 executed transitions')
        if smoke['config_hash'] != hashlib.sha256(config_bytes).hexdigest() or smoke.get('source_sha256') != sources:
            raise ValueError('Source or config changed after smoke; run a new smoke before scaling')
        # Recompute statistics from raw data, then independently validate replay.
        from physical_prior.statistics import dataset_statistics
        stats = dataset_statistics(smoke_path)
        report = validate_dataset(smoke_path, replay_count=config['validation']['replay_count'])
        if not stats['coverage_pass'] or not report['passed']:
            raise ValueError('Smoke coverage or replay validation failed; do not scale')
        approved_smoke = {'path': str(smoke_path.resolve()), 'code_commit': smoke['code_commit'],
                          'config_hash': smoke['config_hash'], 'model_hash': smoke['model_hash'],
                          'coverage_gates': stats['coverage_gates']}
    output.mkdir(parents=True, exist_ok=False)
    (output / 'environment').mkdir()
    (output / 'splits').mkdir()
    source_xml = Path(__file__).with_name('planar_push.xml')
    shutil.copyfile(source_xml, output / 'environment/scene.xml')
    (output / 'environment/config.yaml').write_bytes(config_bytes)
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    model_hash = hashlib.sha256(source_xml.read_bytes()).hexdigest()
    atomic_json(output / 'schema.json', schema_definition())
    d1_target = int(round(budget * config['collection']['d1_fraction']))
    targets = {'random_motor': d1_target, 'contact_exploration': budget - d1_target}
    counts = dict.fromkeys(targets, 0)
    manifest = {'schema_version': '1.0', 'environment_id': 'planar_push_v1',
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'code_commit': commit, 'config_hash': config_hash, 'model_hash': model_hash,
                'source_sha256': sources, 'frozen_from_smoke': approved_smoke,
                'seed': config['seed'], 'requested_transitions': budget, 'mode_targets': targets,
                'status': 'collecting', 'episodes': [], 'output_path': str(output.resolve()),
                'versions': {name: importlib.metadata.version(name) for name in
                             ['mujoco', 'gymnasium', 'numpy', 'h5py']}}
    atomic_json(output / 'manifest.json', manifest)
    started = time.perf_counter()
    env = PlanarPushEnv(config['environment'])
    episode_number, d2_number, root_number = 0, 0, 0
    last_progress = started

    def record(policy, steps, mode, lineage, seed, branch=None, capture=False):
        nonlocal episode_number, last_progress
        episode_id = f'ep_{episode_number:06d}'
        episode_number += 1
        metadata = env.metadata_for_episode()
        metadata.update(episode_id=episode_id, schema_version='1.0', seed=int(seed),
                        lineage_id=lineage, collection_mode=mode, code_commit=commit,
                        split=split_for_lineage(lineage, int(config['seed'])),
                        config_hash=config_hash, model_hash=model_hash,
                        task=None, controller_checkpoint=None,
                        counterfactual_group_id=lineage if capture or branch is not None else None,
                        collection_policy=deepcopy(policy.metadata),
                        policy_rng_state=deepcopy(policy.rng.bit_generator.state) if hasattr(policy, 'rng') else None,
                        seed_lineage={'dataset': int(config['seed']), 'episode': int(seed), 'root': lineage},
                        branch=branch, termination_reason=None)
        recorder = EpisodeRecorder(metadata)
        recorder.append_state(env.read_physical_state())
        snapshot = None
        for step in range(steps):
            action = np.asarray(policy.act(env, step), dtype=np.float32)
            _, _, terminated, truncated, info = env.step(action)
            if step == steps - 1 and not terminated and not truncated:
                truncated = True
                info['termination_reason'] = 'branch_horizon' if branch is not None else 'budget_exhausted'
            recorder.append_transition(action, info, terminated, truncated)
            recorder.append_state(env.read_physical_state())
            if capture and step + 1 == config['collection']['branch_capture_step']:
                snapshot = env.save_state()
            if terminated or truncated:
                break
        metadata, arrays = recorder.finish()
        shard = writer.write_episode(metadata, arrays)
        count = metadata['num_steps']
        counts[mode] += count
        entry = {'episode_id': episode_id, 'shard': shard, 'num_steps': count,
                 'lineage_id': lineage, 'collection_mode': mode,
                 'counterfactual_group_id': metadata['counterfactual_group_id'],
                 'termination_reason': metadata['termination_reason']}
        manifest['episodes'].append(entry)
        if 'environment_metadata' not in manifest:
            manifest['environment_metadata'] = env.metadata_for_episode()
        now = time.perf_counter()
        if now - last_progress > 10:
            manifest.update(executed_transitions=sum(counts.values()), mode_counts=counts.copy(),
                            collection_seconds=now - started)
            atomic_json(output / 'manifest.json', manifest)
            print(f'{sum(counts.values())}/{budget} transitions; {episode_number} episodes; '
                  f'{sum(counts.values()) / (now - started):.1f} transitions/s', flush=True)
            last_progress = now
        return episode_id, snapshot

    try:
        with ShardWriter(output, config['collection']['episodes_per_shard']) as writer:
            while sum(counts.values()) < budget:
                # Interleave collectors in proportion to their transition budgets.
                available = [mode for mode in targets if counts[mode] < targets[mode]]
                mode = min(available, key=lambda name: counts[name] / max(1, targets[name]))
                seed = int(config['seed']) + root_number * 1000
                lineage = f'root_{root_number:06d}'
                root_number += 1
                if mode == 'random_motor':
                    env.reset(seed=seed)
                    policy = RandomMotor(config['collection'], seed + 17)
                    capture = False
                else:
                    policy = ContactExploration(config['collection'], seed + 17, direction_index=d2_number)
                    policy.reset_environment(env)
                    capture = d2_number % config['collection']['branch_every_d2'] == 0
                    d2_number += 1
                remaining = targets[mode] - counts[mode]
                source_episode, snapshot = record(policy, min(env.max_episode_steps, remaining),
                                                  mode, lineage, seed, capture=capture)
                if snapshot is not None:
                    for branch in range(config['collection']['branch_count']):
                        remaining = targets[mode] - counts[mode]
                        if remaining <= 0:
                            break
                        env.restore_state(snapshot)
                        branch_policy = BranchMotor(policy.normal, policy.tangent, branch)
                        record(branch_policy, min(config['collection']['branch_steps'], remaining),
                               mode, lineage, seed, branch={'source_episode': source_episode,
                                    'source_step': config['collection']['branch_capture_step'],
                                    'branch_index': branch})
        splits = split_episodes(manifest['episodes'], int(config['seed']))
        for name, ids in splits.items():
            atomic_json(output / f'splits/{name}.json', ids)
        elapsed = time.perf_counter() - started
        manifest.update(status='collected', executed_transitions=sum(counts.values()), mode_counts=counts,
                        collection_seconds=elapsed, transitions_per_second=sum(counts.values()) / elapsed,
                        dataset_bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))
        atomic_json(output / 'manifest.json', manifest)
    except BaseException as exc:
        manifest.update(status='failed', failure=f'{type(exc).__name__}: {exc}',
                        executed_transitions=sum(counts.values()), mode_counts=counts,
                        collection_seconds=time.perf_counter() - started)
        atomic_json(output / 'manifest.json', manifest)
        raise
    finally:
        env.close()
    return manifest
