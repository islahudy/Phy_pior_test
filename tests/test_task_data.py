import json

import numpy as np
import pytest

from test_dataset import real_dataset  # noqa: F401


@pytest.fixture
def task_data(real_dataset, tmp_path):
    from physical_prior.task_data import TaskData, prepare_task_data
    root = tmp_path / 'tasks'
    prepare_task_data(real_dataset, root, counts=(1, 1, 1))
    return TaskData(root)


def test_task_windows_complete_train_only_and_disjoint(task_data):
    from physical_prior.task_data import fit_task_normalizers
    banks = [task_data.bank(split) for split in ('train', 'val', 'test')]
    seeds = [m['initial_snapshot']['reset_seed'] for b in banks for m in b['episodes']]
    assert len(set(seeds)) == 3
    train = task_data.batch('train')
    assert train['actions'].shape == (191, 10, 3)
    assert train['goal'].shape == (191, 7)
    assert train['indices'][-1].tolist() == [0, 190]
    assert np.all(train['goal'][:, -3:] == [1, 1, 0])
    assert task_data.normalizers == fit_task_normalizers(train)
    banks[1]['arrays']['states'][:] = 1000
    assert task_data.normalizers == fit_task_normalizers(train)
    # No windows may incorporate padding from early termination.
    banks[0]['arrays']['lengths'][0] = 12
    assert task_data.batch('train')['indices'].tolist() == [[0, 0], [0, 1], [0, 2]]


def test_task_bank_hash_and_overlap_guards(task_data, real_dataset, tmp_path):
    from physical_prior.task_data import TaskData, prepare_task_data
    with pytest.raises(ValueError, match='seed ranges'):
        prepare_task_data(real_dataset, tmp_path / 'overlap', counts=(1, 1, 1), seeds=(100, 100, 300))
    with pytest.raises(FileExistsError):
        prepare_task_data(real_dataset, task_data.root, counts=(1, 1, 1))
    path = task_data.root / 'val/episodes.json'
    metadata = json.loads(path.read_text())
    metadata[0]['goal_xy'][0] += .01
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='hash'):
        TaskData(task_data.root)
