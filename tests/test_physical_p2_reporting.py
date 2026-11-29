from physical_prior.physical_p2_reporting import execution_gate


def test_gate_never_passes_sparse_or_failed_strata():
    good = {'count': 100, 'groups': 20, 'success_rate': .85, 'sufficient': True}
    metrics = {key: dict(good) for key in ('all', 'contact', 'approach', 'reposition')}
    assert execution_gate(metrics, ('contact', 'approach', 'reposition'))['status'] == 'pass'
    metrics['reposition'].update(count=4, groups=2, sufficient=False)
    assert execution_gate(metrics, ('contact', 'approach', 'reposition'))['status'] == 'incomplete'
    metrics['contact']['success_rate'] = .69
    assert execution_gate(metrics, ('contact', 'approach', 'reposition'))['status'] == 'fail'
