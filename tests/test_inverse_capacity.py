import numpy as np
import pytest
import torch

from test_physical_model import unit_stats
from test_dataset import real_dataset  # noqa: F401


def test_grid_parameters_and_effect_only_state_independence():
    from experiments.inverse_capacity.model import CapacityInverse, experiment_grid, parameter_count
    jobs = experiment_grid()
    assert len(jobs) == len({j['name'] for j in jobs}) == 54
    assert [j['seed'] for j in jobs[:18]] == [0] * 18
    norm = {**unit_stats(), 'horizon': 10}
    for condition in ('effect_only', 'state_effect'):
        for depth in (1, 3, 6):
            model = CapacityInverse(norm, condition, 8, depth)
            assert sum(p.numel() for p in model.parameters()) == parameter_count(condition, 8, depth)
            state, effect = torch.randn(2, 18), torch.randn(2, 5)
            actions = model.inverse_chunk(state, effect)
            assert actions.shape == (2, 10, 3)
            assert actions.abs().max() <= 1
            if condition == 'effect_only':
                torch.testing.assert_close(actions, model.inverse_chunk(state * 7, effect), rtol=0, atol=0)


def test_metrics_all_timesteps_units_and_episode_bootstrap():
    from experiments.inverse_capacity.metrics import reconstruction_metrics
    truth = np.zeros((4, 10, 3))
    prediction = truth.copy()
    prediction[:, -1] = 1
    masks = {'all': np.ones(4, bool)}
    result = reconstruction_metrics(prediction, truth, np.array(['a','a','b','b']), masks)['all']
    assert result['mse'] == pytest.approx(.1)
    assert result['mae'] == pytest.approx(.1)
    assert result['rmse_rad_s'] == pytest.approx(1.5 * np.sqrt(.1))
    assert result['per_step_mse'] == [0.] * 9 + [1.]
    assert result['episode_groups'] == 2
    assert result['mse_episode_bootstrap_ci95'] == pytest.approx([.1, .1])


def test_sampling_is_architecture_independent():
    from experiments.inverse_capacity.model import CapacityInverse
    from experiments.inverse_capacity.training import sample_indices
    draws = []
    for width in (8, 32):
        CapacityInverse({**unit_stats(), 'horizon': 10}, 'effect_only', width, 3)
        generator = torch.Generator().manual_seed(1000)
        draws.append(torch.cat([sample_indices(50, 8, generator) for _ in range(5)]))
    torch.testing.assert_close(draws[0], draws[1], rtol=0, atol=0)


def test_full_replay_gate_checks_initial_intermediate_and_length():
    from experiments.inverse_capacity.diagnostics import replay_gate
    initial=np.zeros((2,18))
    future=np.zeros((2,10,18))
    trace=np.zeros((2,11,18))
    assert replay_gate(initial,future,trace,[10,10],[False,False])['passed']
    trace[0,4,0]=.001
    assert not replay_gate(initial,future,trace,[10,10],[False,False])['passed']
    trace[:]=0
    assert not replay_gate(initial,future,trace,[9,10],[False,False])['passed']
    trace[0,0,0]=.001
    assert not replay_gate(initial,future,trace,[10,10],[False,False])['passed']


def test_capacity_training_checkpoint_metrics_and_exclusive_output(real_dataset, tmp_path):
    import json
    from experiments.inverse_capacity.training import train_capacity
    from physical_prior.learning_data import LearningData
    from physical_prior.physical_training import load_checkpoint
    data = LearningData(real_dataset)
    data.export(tmp_path/'derived')
    config = dict(dataset=str(real_dataset), derived=str(tmp_path/'derived'), condition='state_effect',
                  width=8, depth=2, seed=0, max_steps=2, validation_interval=1, batch_size=8,
                  learning_rate=1., weight_decay=.0001, gradient_clip=1., device='cpu')
    result = train_capacity(config, tmp_path/'run')
    assert result['complete'] and result['steps'] == 2
    assert result['train_windows'] == len(data.indices('train', 10))
    assert result['validation_windows'] == len(data.indices('val', 10))
    assert result['normalizers_split'] == 'train'
    assert result['parameters'] > 0
    checkpoint = load_checkpoint(tmp_path/'run/best.pt')
    rows = [json.loads(line) for line in (tmp_path/'run/metrics.jsonl').read_text().splitlines()]
    assert checkpoint['step'] == min(rows, key=lambda r:r['validation_mse'])['step']
    assert checkpoint['step'] < config['max_steps']  # Intentional overshoot exercises early selection.
    import hashlib
    generator=torch.Generator().manual_seed(1000)
    digest=hashlib.sha256()
    for _ in range(checkpoint['step']):
        digest.update(torch.randint(result['train_windows'],(8,),generator=generator).numpy().tobytes())
    assert checkpoint['sampling_sha256'] == digest.hexdigest()
    assert set(result['best']) == {'train','val'}
    assert result['best']['val']['all']['count'] == result['validation_windows']
    from experiments.inverse_capacity.diagnostics import evaluate_capacity
    diagnostic=evaluate_capacity(tmp_path/'run/best.pt',tmp_path/'diagnostic')
    assert diagnostic['replay_gate']['passed']
    assert diagnostic['replay_gate']['max_state_error'] < 1e-6
    assert diagnostic['metrics']['replay']['all']['success_rate'] == 1
    with pytest.raises(FileExistsError):
        train_capacity(config, tmp_path/'run')
