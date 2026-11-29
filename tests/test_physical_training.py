import copy
import json

import pytest
import torch

from test_dataset import real_dataset  # noqa: F401
from physical_prior.learning_data import LearningData
from physical_prior.physical_training import train_physical, load_checkpoint


def training_config(root, derived):
    return dict(dataset=str(root), derived=str(derived), variant='direct_independent', horizon=1,
                effect_dim=5, width=16, objective='both', action_agnostic=False,
                learning_rate=.001, weight_decay=.0001, batch_size=8, max_steps=4,
                validation_interval=2, gradient_clip=1., torch_threads=1, seed=0, overfit_samples=0)


@pytest.mark.parametrize('horizon,dim,device', [(1, 5, 'cpu'), (10, 3, 'cpu'),
    pytest.param(10, 5, 'cuda:0', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_resume_is_identical_and_outputs_are_exclusive(real_dataset, tmp_path, horizon, dim, device):
    derived = tmp_path / 'derived'
    LearningData(real_dataset).export(derived)
    config = training_config(real_dataset, derived)
    config.update(horizon=horizon, effect_dim=dim, device=device)
    train_physical(config, tmp_path / 'full')
    shorter = {**config, 'max_steps': 2}
    train_physical(shorter, tmp_path / 'part')
    train_physical(config, tmp_path / 'resumed', resume=tmp_path / 'part/last.pt')
    full = load_checkpoint(tmp_path / 'full/last.pt')
    resumed = load_checkpoint(tmp_path / 'resumed/last.pt')
    for name in full['model']:
        torch.testing.assert_close(full['model'][name], resumed['model'][name], rtol=0, atol=0)
    assert torch.equal(full['rng']['sampler'], resumed['rng']['sampler'])
    assert full['step'] == resumed['step'] == 4
    assert full['best'] == resumed['best']
    for role in ('forward', 'inverse'):
        a = load_checkpoint(tmp_path / f'full/best_{role}.pt')
        b = load_checkpoint(tmp_path / f'resumed/best_{role}.pt')
        assert a['step'] == b['step']
        for name in a['model']:
            torch.testing.assert_close(a['model'][name], b['model'][name], rtol=0, atol=0)
    assert (tmp_path / 'resumed/best_forward.pt').is_file()
    assert (tmp_path / 'resumed/best_inverse.pt').is_file()
    with pytest.raises(FileExistsError):
        train_physical(config, tmp_path / 'full')
    with pytest.raises(ValueError, match='resume configuration'):
        train_physical({**config, 'learning_rate': .1}, tmp_path / 'bad', resume=tmp_path / 'part/last.pt')


def test_independent_objective_does_not_update_other_network(real_dataset, tmp_path):
    derived = tmp_path / 'derived'
    LearningData(real_dataset).export(derived)
    config = {**training_config(real_dataset, derived), 'objective': 'forward'}
    train_physical({**config, 'max_steps': 0}, tmp_path / 'initial')
    train_physical(config, tmp_path / 'trained')
    initial = load_checkpoint(tmp_path / 'initial/last.pt')['model']
    final = load_checkpoint(tmp_path / 'trained/last.pt')['model']
    assert any(not torch.equal(v, final[k]) for k, v in initial.items() if k.startswith('forward_net.'))
    assert all(torch.equal(v, final[k]) for k, v in initial.items() if k.startswith('inverse_net.'))
    rows = [json.loads(line) for line in (tmp_path / 'trained/metrics.jsonl').read_text().splitlines()]
    assert rows[-1]['validation']['forward'] >= 0


def test_off_grid_extension_is_rejected_to_preserve_checkpoint_selection(real_dataset, tmp_path):
    derived = tmp_path / 'derived'
    LearningData(real_dataset).export(derived)
    config = {**training_config(real_dataset, derived), 'seed': 3, 'learning_rate': .03,
              'validation_interval': 4, 'max_steps': 3}
    train_physical(config, tmp_path / 'part')
    with pytest.raises(ValueError, match='scheduled validation boundary'):
        train_physical({**config, 'max_steps': 4}, tmp_path / 'resumed', resume=tmp_path / 'part/last.pt')
    assert not (tmp_path / 'resumed').exists()
