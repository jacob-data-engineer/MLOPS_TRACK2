from copy import deepcopy
from types import SimpleNamespace
import pytest
from ppe_pipeline_api.chain import experiment_auto_export as ae
from ppe_pipeline_api.routers.track2_training_variants import AutoExportPlan


@pytest.fixture
def environment(monkeypatch):
    plan = dict(ae.KEY, enabled=False)
    runs, exports, calls = [], {}, []
    def put(Item):
        plan.clear();plan.update(deepcopy(Item))
    monkeypatch.setattr(ae.record_store, 'enabled', lambda: True)
    monkeypatch.setattr(ae.record_store, 'Table', lambda *a: SimpleNamespace(
        get_item=lambda **kw:{'Item':deepcopy(plan)},put_item=put))
    monkeypatch.setattr(ae.variants,'list_summaries',lambda:deepcopy(runs))
    monkeypatch.setattr(ae.variants,'now',lambda:'2026-11-29T12:00:00+00:00')
    monkeypatch.setattr(ae.cv,'_rows',lambda sql,params: [exports[params[0]]] if params[0] in exports else [])
    def start(kind, ident, **kw):
        calls.append((kind,ident,kw))
        row={'id':ae.export_id(ident),'state':'building','label':'test'}
        exports[row['id']]=row
        return row
    monkeypatch.setattr(ae.cv,'start_export',start)
    return plan,runs,exports,calls


def run(ident,state='Completed',created='2026-11-29T13:00:00+00:00'):
    return dict(id=ident,state=state,created_at=created,run_number=96,baseline_arn='arn:baseline',
        variants=[dict(name='Epoch2',state='Succeeded',model_package_arn='arn:Epoch2')])


def enable(**kw):
    payload=AutoExportPlan(enabled=True,bucket='track2-s3',prefix='Test',**kw).model_dump()
    return ae.save.__wrapped__(payload)


def test_future_and_inflight_but_not_historical_or_unfinished(environment):
    plan,runs,exports,calls=environment
    runs.extend([run('old',created='2026-11-28'),run('inflight','Training',created='2026-11-28')])
    enable()
    ae.check.__wrapped__();assert not calls
    runs[1]['state']='Completed'
    ae.check.__wrapped__()
    assert calls[0][1]=='inflight'
    assert calls[0][2]['prefix']=='Test/run-96'
    assert calls[0][2]['model_package_arns']==['arn:Epoch2','arn:baseline']
    assert calls[0][2]['include_images'] and calls[0][2]['include_metadata']
    for _ in range(3):ae.check.__wrapped__()
    assert len(calls)==1
    runs.append(run('future'));ae.check.__wrapped__()
    assert len(calls)==2


def test_options_disable_and_existing_failed_export(environment):
    plan,runs,exports,calls=environment
    enable(include_baseline=False,package_options=dict(format='folder',compression='maximum',include_images=False))
    runs.append(run('new'))
    ae.check.__wrapped__()
    options=calls[0][2]
    assert options['format']=='folder' and options['include_images'] is False
    assert options['model_package_arns']==['arn:Epoch2']
    exports[ae.export_id('new')]['state']='failed'
    ae.check.__wrapped__();assert len(calls)==1
    ae.save.__wrapped__(AutoExportPlan(enabled=False,bucket='other-bucket').model_dump())
    assert plan['bucket']=='other-bucket'
    runs.append(run('later'));ae.check.__wrapped__();assert len(calls)==1


def test_validation_and_enable_edit_keeps_original_boundary(environment):
    plan,runs,exports,calls=environment
    with pytest.raises(ValueError):enable(include_variants=False,include_baseline=False)
    with pytest.raises(ValueError):enable(package_options=dict(include_model=False,include_images=False,include_metadata=False))
    enable();boundary=plan['enabled_at']
    runs.append(run('new'));enable()
    assert plan['enabled_at']==boundary
    ae.check.__wrapped__();assert calls


def test_capacity_failure_retries_without_claiming_export(environment,monkeypatch):
    plan,runs,exports,calls=environment
    enable();runs.append(run('new'))
    original=ae.cv.start_export
    monkeypatch.setattr(ae.cv,'start_export',lambda *a,**kw:(_ for _ in ()).throw(ValueError('Two exports already building')))
    ae.check.__wrapped__()
    assert plan['last_result']['state']=='waiting' and not exports
    monkeypatch.setattr(ae.cv,'start_export',original)
    ae.check.__wrapped__();assert len(calls)==1


def test_persisted_idempotency_survives_lost_watcher_response(monkeypatch):
    from ppe_pipeline_api.data import catalog_view as cv
    row={'id':ae.export_id('run'),'state':'building','label':'Run 96'}
    monkeypatch.setattr(cv,'_rows',lambda *a:[row])
    monkeypatch.setattr(cv,'_plan',lambda *a:pytest.fail('Existing job must not be planned or launched again'))
    assert cv.start_export('experiment','run',idempotency_key='experiment-auto/run')==row
