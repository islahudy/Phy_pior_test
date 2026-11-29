from physical_prior.physical_p2_reporting import execution_gate
import pytest


def test_gate_never_passes_sparse_or_failed_strata():
    good = {'count': 100, 'groups': 20, 'success_rate': .85, 'sufficient': True}
    metrics = {key: dict(good) for key in ('all', 'contact', 'approach', 'reposition')}
    assert execution_gate(metrics, ('contact', 'approach', 'reposition'))['status'] == 'pass'
    metrics['reposition'].update(count=4, groups=2, sufficient=False)
    assert execution_gate(metrics, ('contact', 'approach', 'reposition'))['status'] == 'incomplete'
    metrics['contact']['success_rate'] = .69
    assert execution_gate(metrics, ('contact', 'approach', 'reposition'))['status'] == 'fail'
    metrics = {key: dict(good) for key in ('all', 'contact', 'approach', 'reposition')}
    metrics['natural_all'] = {'success_rate': .79}
    assert execution_gate(metrics, ('contact', 'approach', 'reposition'))['status'] == 'fail'


def test_aggregation_rejects_different_expert_bank_or_controller():
    from physical_prior.physical_p2_reporting import validate_execution_pair
    chunk = dict(checkpoint_hash='controller-A', horizon=10, effect_dim=5, training_seed=0,
                 data_fingerprint='data-A', split='val')
    oracle = {**chunk, 'bank_hash': 'bank-A', 'oracle': True}
    validate_execution_pair(chunk, oracle, 'bank-A', 5, 0)
    with pytest.raises(ValueError, match='bank'):
        validate_execution_pair(chunk, oracle, 'bank-B', 5, 0)
    with pytest.raises(ValueError, match='controller'):
        validate_execution_pair(chunk, {**oracle, 'checkpoint_hash': 'controller-B'}, 'bank-A', 5, 0)
