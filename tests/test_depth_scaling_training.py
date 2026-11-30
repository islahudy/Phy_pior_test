import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.depth_scaling.data import collect_group


def module():
    try:return importlib.import_module('experiments.depth_scaling.training')
    except ModuleNotFoundError:pytest.fail('validation-selected trainer missing')


def test_early_stop_ignores_tiny_resets_but_keeps_actual_best():
    t=module();stop=t.EarlyStopping(patience=3,min_delta=.01,min_steps=0)
    assert not stop.update(1.,0)
    assert not stop.update(.8,1)
    assert not stop.update(.799,2)
    assert not stop.update(.798,3)
    assert stop.update(.797,4)
    assert stop.best==.797 and stop.best_step==4
    with pytest.raises(ValueError):stop.update(float('nan'),5)


def test_real_improvement_and_minimum_training_delay_stop():
    t=module();stop=t.EarlyStopping(patience=2,min_delta=.01,min_steps=5)
    for step,value in enumerate([1.,.8,.9,.7,.8]):assert not stop.update(value,step)
    assert stop.update(.9,5)
    assert stop.best_step==3


def test_exact_minimum_improvement_resets_patience_but_plateau_does_not():
    t=module();stop=t.EarlyStopping(patience=1,min_delta=.125,min_steps=0)
    assert not stop.update(1.,0)
    assert not stop.update(.875,1)
    assert stop.bad==0
    flat=t.EarlyStopping(patience=1,min_delta=0.,min_steps=0)
    assert not flat.update(1.,0)
    assert flat.update(1.,1)


def test_budget_takes_precedence_when_patience_expires_at_last_step(tmp_path):
    t=module();pool=tmp_path/'data'
    collect_group({'group':'S0','sizes':[8,16,32],'validation_count':8,'test_count':8,
                   'shard_size':8,'namespace':779},pool)
    config={'group':'S0','dataset':str(pool),'train_count':8,'depth':1,'seed':0,
            'max_steps':2,'evaluation_interval':1,'batch_size':8,'patience':2,
            'min_steps':0,'min_delta':1000000.,'device':'cpu'}
    output=tmp_path/'fit';result=t.train(config,output)
    assert result['completed_steps']==2
    assert result['stop_reason']=='budget'
    t.validate_training(output,config,t.source_assets())
    result['stop_reason']='early_stopping'
    (output/'training_summary.json').write_text(json.dumps(result))
    with pytest.raises(ValueError,match='stopping reason'):
        t.validate_training(output,config,t.source_assets())


def test_train_uses_validation_selection_without_test_files(tmp_path):
    t=module();pool=tmp_path/'data'
    collect_group({'group':'S0','sizes':[8,16,32],'validation_count':8,'test_count':8,'shard_size':8,'namespace':777},pool)
    test_file=pool/'test_0000.npz';test_file.rename(pool/'sealed_test.npz')
    results=[]
    for depth in (1,3):
        config={'group':'S0','dataset':str(pool),'train_count':8,'depth':depth,'seed':0,
                'max_steps':12,'evaluation_interval':4,'batch_size':8,'patience':10,'min_steps':0,'device':'cpu'}
        output=tmp_path/f'd{depth}';result=t.train(config,output)
        checked=t.validate_training(output,config,t.source_assets())
        records=[json.loads(x) for x in (output/'metrics.jsonl').read_text().splitlines()]
        assert result['best_step']==min(records,key=lambda x:x['validation']['nmse'])['step']
        assert checked['selection']=='minimum_validation_nmse'
        assert result['completed_steps']==12 and result['stop_reason']=='budget'
        assert 'test' not in result and all('test' not in x for x in records)
        results.append(records[1]['sampler_hash'])
        model,batch=t.load_for_scoring(output/'best_validation.pt',pool,'validation','cpu')
        small=t.score(model,batch,3);large=t.score(model,batch,8)
        assert small['nmse']==pytest.approx(large['nmse'],rel=1e-5)
        with pytest.raises(FileExistsError):t.train(config,output)
    assert results[0]==results[1]
    test_file.with_name('sealed_test.npz').rename(test_file)


def test_normalization_is_identical_across_nested_scales(tmp_path):
    t=module();pool=tmp_path/'data'
    collect_group({'group':'S1','sizes':[8,16,32],'validation_count':8,'test_count':8,'shard_size':8,'namespace':778},pool)
    summaries=[]
    for count in (8,32):
        summaries.append(t.train({'group':'S1','dataset':str(pool),'train_count':count,'depth':1,'seed':0,
                          'max_steps':1,'evaluation_interval':1,'batch_size':8,'min_steps':0},tmp_path/f'n{count}'))
    assert summaries[0]['normalizers']==summaries[1]['normalizers']
    assert summaries[0]['normalization_count']==8
