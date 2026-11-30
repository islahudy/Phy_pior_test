import importlib
import json

import numpy as np
import pytest
import torch

from experiments.depth_complexity.data import collect_dataset


def module(name):
    try:
        return importlib.import_module('experiments.depth_complexity.'+name)
    except ModuleNotFoundError:
        pytest.fail('depth fitting implementation is missing')


def test_nmse_balances_dimensions_and_rejects_constant_actions():
    train=module('training')
    actions=np.tile(np.array([[[-1.,-2.],[1.,2.]]]),(4,5,1))
    values={'states':np.ones((4,11,3)), 'effect':np.zeros((4,2)), 'actions':actions}
    norms=train.fit_normalizers(values)
    np.testing.assert_allclose(norms['action_scale'],[1,2])
    np.testing.assert_allclose(norms['input_scale'],np.ones(5))
    result=train.errors(torch.zeros_like(torch.tensor(actions)),torch.tensor(actions),torch.tensor([1.,2.]))
    assert result['nmse']==pytest.approx(1.)
    assert result['mse']==pytest.approx(2.5)
    values['actions'][:,:,1]=0
    with pytest.raises(ValueError,match='constant'): train.fit_normalizers(values)


def test_training_has_stable_sampler_and_train_selected_checkpoint(tmp_path):
    training=module('training'); reporting=module('reporting')
    dataset=tmp_path/'data'; collect_dataset('S0',dataset,{'train':8,'validation':4,'test':4},seed=59)
    summaries=[]
    for depth in (1,3):
        config={'group':'S0','dataset':str(dataset),'depth':depth,'seed':2,'max_steps':12,'evaluation_interval':4,'batch_size':8,'device':'cpu'}
        output=tmp_path/f'd{depth}'; result=training.train(config,output)
        summaries.append(result)
        checked=reporting.validate_run(output)
        assert checked['completed_steps']==12
        metrics=[json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
        assert result['best_step']==min(metrics,key=lambda x:x['train']['nmse'])['step']
        ckpt=torch.load(output/'best_fit.pt',weights_only=False,map_location='cpu')
        assert ckpt['selection']=='minimum_full_train_nmse'
        assert ckpt['step']==result['best_step']
        assert all(np.isfinite(result['best'][split]['nmse']) for split in ('train','validation','test'))
        assert result['baselines']['train']['nmse']==pytest.approx(1.,abs=1e-5)
        with pytest.raises(FileExistsError): training.train(config,output)
    assert summaries[0]['sampler_hash']==summaries[1]['sampler_hash']
    path=tmp_path/'d1'/'best_fit.pt'
    with path.open('ab') as f:f.write(b'bad')
    with pytest.raises(ValueError,match='hash'): reporting.validate_run(tmp_path/'d1')


def test_aggregation_rejects_incomplete_grid(tmp_path):
    with pytest.raises(ValueError,match='incomplete'):
        module('reporting').aggregate(tmp_path)


def test_grid_identity_catches_duplicated_seed_even_with_updated_file_hash(tmp_path):
    q=importlib.import_module('experiments.depth_complexity.queue')
    reporting=module('reporting'); root=tmp_path/'run'; launch=q.register(root)
    reporting.validate_grid_identity(root,launch)
    path=root/'configs/S0_d1_s1.json'
    config=json.loads(path.read_text()); config['seed']=0
    path.write_text(json.dumps(config))
    from experiments.depth_complexity.data import digest
    launch['assets'][str(path)]=digest(path)
    with pytest.raises(ValueError,match='grid'):reporting.validate_grid_identity(root,launch)


def test_aggregate_binds_completed_summary_hash(tmp_path):
    reporting=module('reporting'); path=tmp_path/'S0_d1_s0'; path.mkdir()
    summary=path/'summary.json'; summary.write_text('{"test_nmse":0.5}')
    from experiments.depth_complexity.data import digest
    job={'state':'complete','summary_hash':digest(summary)}
    assert reporting.completed_summary(tmp_path,'S0_d1_s0',job)['test_nmse']==.5
    summary.write_text('{"test_nmse":0.01}')
    with pytest.raises(ValueError,match='hash'):reporting.completed_summary(tmp_path,'S0_d1_s0',job)
