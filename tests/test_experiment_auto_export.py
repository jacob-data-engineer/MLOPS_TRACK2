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

@pytest.mark.parametrize('metric,base,variant,winner', [('recall',.8,.7,'arn:baseline'),('f1',.4,.9,'arn:Epoch2'),('mAP50',.7,.7,'arn:baseline'),('precision',0,0,'arn:baseline')])
def test_highest_shared_metric_exports_exactly_one(environment,metric,base,variant,winner):
    plan,runs,exports,calls=environment
    enable(highest_ranked_only=True,ranking_metric=metric,include_baseline=False)
    item=run('new')
    item['comparison']={'result':{'rows':[{'id':'arn:baseline',metric:base},{'id':'arn:Epoch2',metric:variant}]}}
    runs.append(item)
    ae.check.__wrapped__()
    assert calls[0][2]['model_package_arns']==[winner]
    assert calls[0][2]['prefix']=='Test/run-96'
    assert plan['include_baseline'] and plan['include_variants']
    ae.check.__wrapped__();assert len(calls)==1

@pytest.mark.parametrize('score',[None,float('nan'),float('inf')])
def test_highest_waits_for_all_shared_scores(environment,score):
    plan,runs,exports,calls=environment
    enable(highest_ranked_only=True,ranking_metric='recall')
    item=run('new');item['comparison']={'result':{'rows':[{'id':'arn:baseline','recall':score},{'id':'arn:Epoch2','recall':.7}]}}
    runs.append(item);ae.check.__wrapped__()
    assert not calls and not exports
    assert 'Waiting for a shared recall' in plan['last_result']['error']
    item['comparison']['result']['rows'][0]['recall']=.9
    ae.check.__wrapped__()
    assert calls[0][2]['model_package_arns']==['arn:baseline']

def test_watches_each_new_completed_run_and_keeps_boundary_when_winner_mode_changes(environment):
    plan,runs,exports,calls=environment
    historical=run('old',created='2026-11-28')
    inflight=run('inflight','Training',created='2026-11-28')
    runs.extend([historical,inflight])
    enable()
    boundary=plan['enabled_at']
    enable(highest_ranked_only=True,ranking_metric='recall')
    assert plan['enabled_at']==boundary and plan['pending_on_enable']==['inflight']
    def results(item,base,variant):
        item['comparison']={'status':'Completed','result':{'rows':[{'id':'arn:baseline','recall':base},{'id':'arn:Epoch2','recall':variant}]}}
    results(inflight,.9,.5)
    ae.check.__wrapped__();assert not calls
    inflight['state']='Completed';ae.check.__wrapped__()
    assert calls[-1][1]=='inflight' and calls[-1][2]['model_package_arns']==['arn:baseline']
    future=run('future','Comparing');future['run_number']=97;results(future,.4,.8);runs.insert(0,future)
    ae.check.__wrapped__();assert len(calls)==1
    future['state']='Completed';ae.check.__wrapped__()
    assert calls[-1][1]=='future' and calls[-1][2]['model_package_arns']==['arn:Epoch2']
    assert calls[-1][2]['prefix']=='Test/run-97'
    for _ in range(3):ae.check.__wrapped__()
    assert len(calls)==2 and all(c[1]!='old' for c in calls)
