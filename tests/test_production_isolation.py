import json
import pytest
from fastapi import HTTPException
from ppe_pipeline_api import record_store
from ppe_pipeline_api.data.production_cutover import paused_item
from ppe_pipeline_api.routers import track2_models as models
from ppe_pipeline_api.chain import training_control

@pytest.mark.parametrize('schema,allowed',[('track2_prod',True),('track2_dev',True),('track2_dev_test',True),('public',False),('track2_prod_bad',False)])
def test_sql_environment_schemas(monkeypatch,schema,allowed):
    monkeypatch.setenv('TRACK2_RECORD_BACKEND','postgres')
    monkeypatch.setenv('CATALOG_SCHEMA',schema)
    if allowed:assert record_store.enabled()
    else:
        with pytest.raises(ValueError):record_store.enabled()

def test_clone_pauses_only_automation_not_paths():
    original={'kind':'config','body':json.dumps({'mode':'schedule','bucket':'same-bucket','prefix':'same/path','retrain_schedule':{'trigger':'clock','enabled':True,'at':'09:00'},'dataset_assemble':{'root':'same/root'}})}
    result=json.loads(paused_item(original)['body'])
    assert result['bucket']=='same-bucket' and result['prefix']=='same/path'
    assert result['retrain_schedule']['at']=='09:00' and result['retrain_schedule']['trigger']=='off'
    assert result['dataset_assemble']['root']=='same/root'
    assert json.loads(original['body'])['mode']=='schedule'
    assert paused_item({'kind':'experiment_auto_export','enabled':True,'bucket':'same'})=={'kind':'experiment_auto_export','enabled':False,'bucket':'same'}

def test_stop_cannot_fall_back_to_other_environment(monkeypatch):
    monkeypatch.setattr(record_store,'enabled',lambda:True)
    monkeypatch.setattr(training_control,'audits',lambda:[])
    monkeypatch.setattr(models.t2,'get_training_progress',lambda:pytest.fail('Account-wide fallback must not be used'))
    with pytest.raises(HTTPException,match='belongs to this environment'):
        models.stop_training(session=None)
    with pytest.raises(HTTPException,match='cannot be stopped'):
        models.stop_training(models.StopTrainingRequest(include_foreign=True),session=None)
    assert not models.t2.stop_foreign_gpu_jobs()['stopped']

def test_stop_dispatches_only_local_run(monkeypatch):
    monkeypatch.setattr(record_store,'enabled',lambda:True)
    monkeypatch.setattr(training_control,'audits',lambda:[{'id':'prod-run','execution_arn':'arn:prod','status':'Executing'}])
    monkeypatch.setattr(models,'stop_selected_training',lambda payload,session:{'id':payload.run_id})
    assert models.stop_training(session=None)=={'id':'prod-run'}

def test_dump_remap_preserves_copy_payload():
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('remap',Path(__file__).parents[1]/'scripts/remap_clone_schema.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lines=[b'CREATE SCHEMA track2_dev;\n',b'COPY track2_dev.files (id) FROM stdin;\n',b's3://same/track2_dev.file\n',b'\\.\n',b"SELECT pg_catalog.setval('track2_dev.seq', 7, true);\n"]
    result=list(module.remap(lines))
    assert result[0]==b'CREATE SCHEMA track2_prod;\n'
    assert result[1].startswith(b'COPY track2_prod.files')
    assert result[2]==lines[2]
    assert b'track2_prod.seq' in result[4]
    with pytest.raises(ValueError,match='Truncated'):
        list(module.remap(lines[:3]))
