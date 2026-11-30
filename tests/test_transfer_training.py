import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from test_dataset import real_dataset  # noqa: F401
from test_task_data import task_data  # noqa: F401
from test_task_model import norms, physical


def checkpoint(path, data, role):
    m = physical()
    torch.save(dict(normalizers={**norms(), 'delta': {'mean': [0.] * 17, 'scale': [1.] * 17},
                               'horizon': 10, 'effect_dim': 5}, model=m.state_dict(),
                    config=dict(width=8, action_agnostic=False, objective='both', seed=0),
                    selected_for=role, data_fingerprint=data.manifest['source_fingerprint']), path)
    return str(path)


@pytest.mark.parametrize('arm', ['scratch_joint', 'pretrained_joint', 'reference_bc', 'reference_forward'])
def test_tiny_training_and_final_checkpoint_binding(task_data, tmp_path, arm):
    from experiments.transfer_followup.training import train, load_policy
    from experiments.transfer_followup.data import training_batch
    inverse = checkpoint(tmp_path / 'inverse.pt', task_data, 'inverse')
    forward = checkpoint(tmp_path / 'forward.pt', task_data, 'forward')
    offline = training_batch(task_data, 'train')
    # Explicit injected training-only fixture for CPU integration, no held-out data.
    path = tmp_path / 'offline.npz'
    np.savez_compressed(path, state=offline['state'], future=offline['future'], actions=offline['actions'])
    config = dict(data=str(task_data.root), arm=arm, seed=0, width=8, inverse_checkpoint=inverse,
                  forward_checkpoint=forward, max_steps=2, validation_interval=1, batch_size=4,
                  learning_rate=.001, weight_decay=.0001, gradient_clip=1., device='cpu',
                  online_interval=1, online_budget=20, world_updates=1, world_batch=4,
                  offline_fixture=str(path), formal=False)
    output = tmp_path / arm
    train(config, output)
    policy, saved, data = load_policy(output / 'best.pt')
    assert saved['training_complete'] and saved['selected_for'] == 'followup_validation'
    assert data.fingerprint == task_data.fingerprint
    report = json.loads((output / 'test/summary.json').read_text())
    assert report['count'] == 1 and report['checkpoint_hash']
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['sampled_windows'] == 8
    assert summary['online_simulator_steps'] == (40 if arm.startswith('reference') else 0)
    assert summary['best_step'] in (0, 1, 2)
    curves = [json.loads(x) for x in (output / 'metrics.jsonl').read_text().splitlines()]
    assert all('total' in row['training'] for row in curves)
    with pytest.raises(ValueError, match='selected'):
        load_policy(output / 'last.pt')
    if arm.startswith('reference'):
        assert all(not p.requires_grad for p in policy.inverse.parameters())
        collections = json.loads((output / 'collections.json').read_text())
        assert all(np.isfinite(c['world_fit_loss']) for c in collections)
    with pytest.raises(FileExistsError):
        train(config, output)


def test_world_update_only_changes_forward():
    from experiments.transfer_followup.training import fit_world
    world = physical().requires_grad_(False)
    old = deepcopy(world.state_dict())
    state = torch.zeros(4, 18)
    state[:, 13] = 1
    batch = dict(state=state, future=state[:, None].repeat(1, 10, 1), actions=torch.ones(4, 10, 3) * .1)
    optimizer = torch.optim.AdamW(world.forward_net.parameters(), lr=.001)
    fit_world(world, optimizer, batch, batch, 2, 4, torch.Generator().manual_seed(0))
    assert any(not torch.equal(old[k], v) for k, v in world.state_dict().items() if k.startswith('forward_net'))
    assert all(torch.equal(old[k], v) for k, v in world.state_dict().items() if not k.startswith('forward_net'))
    assert all(not p.requires_grad and p.grad is None for p in world.parameters())


def test_snapshot_never_moves_or_aliases_live_parameters():
    from experiments.transfer_followup.training import snapshot
    model = physical()
    ids = [id(p) for p in model.parameters()]
    old = torch.__future__.get_overwrite_module_params_on_conversion()
    try:
        torch.__future__.set_overwrite_module_params_on_conversion(True)
        saved = snapshot(model)
        assert [id(p) for p in model.parameters()] == ids
        with torch.no_grad():
            next(model.parameters()).add_(1)
        assert not torch.equal(saved['forward_net.0.weight'], model.forward_net[0].weight)
    finally:
        torch.__future__.set_overwrite_module_params_on_conversion(old)
