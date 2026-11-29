import io
import pickle
import zipfile
import pytest
from ppe_pipeline_api.data import pt_view

class Model:
    def __init__(self):
        self.names={0:'helmet',1:'person'}
        self.yaml={'nc':2}

def checkpoint(value):
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w') as z:
        z.writestr('model/data.pkl',pickle.dumps(value,protocol=4))
    return out

def test_classes_and_training_metadata():
    got=pt_view.inspect(checkpoint({'model':Model(),'epoch':10,'train_args':{'imgsz':640}}),'best.pt')
    assert got['classes']==[{'id':0,'name':'helmet'},{'id':1,'name':'person'}]
    assert got['metadata']['epoch']==10
    assert got['metadata']['train_args']=={'imgsz':640}

def test_unknown_reducer_never_executes(tmp_path):
    target=tmp_path/'executed'
    class Malicious:
        def __reduce__(self):
            return (eval,(f"__import__('pathlib').Path({str(target)!r}).write_text('bad')",))
    result=pt_view.inspect(checkpoint({'model':Malicious()}),'model.pt')
    assert not target.exists()
    assert result['classes']==[]

def test_weights_only_does_not_invent_classes():
    assert 'not recorded' in pt_view.inspect(checkpoint({'state_dict':{}}),'model.pt')['notice']

@pytest.mark.parametrize('body,name',[(b'','model.pt'),(b'bad','model.pt'),(b'bad','model.exe')])
def test_invalid_upload(body,name):
    with pytest.raises(ValueError):
        pt_view.inspect(io.BytesIO(body),name)

def test_registered_archive_is_read_without_extracting(monkeypatch):
    import tarfile
    from ppe_pipeline_api.routers import track2_pt_view as route
    raw=checkpoint({'model':Model()}).getvalue()
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w:gz') as tar:
        info=tarfile.TarInfo('../../best.pt');info.size=len(raw)
        tar.addfile(info,io.BytesIO(raw))
    monkeypatch.setattr(route.t2.sm,'describe_model_package',lambda **kw:{'InferenceSpecification':{'Containers':[{'ModelDataUrl':'s3://bucket/model.tar.gz'}]}})
    monkeypatch.setattr(route.t2.s3,'get_object',lambda **kw:{'Body':io.BytesIO(archive.getvalue()),'ContentLength':len(archive.getvalue())})
    got=route.registered(route.Registered(arn='arn:model'))
    assert len(got['classes'])==2
    assert got['registry']['arn']=='arn:model'


def test_registry_listing_reads_every_page_without_metrics(monkeypatch):
    from ppe_pipeline_api.routers import track2_pt_view as route
    calls=[]
    def listing(**kwargs):
        calls.append(kwargs)
        if not kwargs.get('NextToken'):
            return {'ModelPackageSummaryList':[{'ModelPackageArn':'arn:model/group/12'}], 'NextToken':'next'}
        return {'ModelPackageSummaryList':[{'ModelPackageArn':'arn:model/baseline/1'}]}
    monkeypatch.setattr(route.t2.sm,'list_model_packages',listing)
    got=route.list_registered()
    assert [r['label'] for r in got['models']]==['group · v12','baseline · v1']
    assert calls[1]['NextToken']=='next'


def test_s3_inspection_reads_selected_object_and_closes_stream(monkeypatch):
    from ppe_pipeline_api import storage
    raw = checkpoint({'model':Model(),'epoch':12}).getvalue()
    body = io.BytesIO(raw)
    calls = []
    monkeypatch.setattr(storage.s3,'head_object',lambda **kw:{'ContentLength':len(raw),'ETag':'version'})
    def get(**kw):
        calls.append(kw)
        return {'Body':body}
    monkeypatch.setattr(storage.s3,'get_object',get)
    got = pt_view.inspect_s3('s3://test-bucket/exports/run-95-Epoch1.pt')
    assert got['filename']=='run-95-Epoch1.pt'
    assert got['classes'][0]['name']=='helmet' and got['metadata']['epoch']==12
    assert got['source_uri']=='s3://test-bucket/exports/run-95-Epoch1.pt'
    assert calls==[{'Bucket':'test-bucket','Key':'exports/run-95-Epoch1.pt','IfMatch':'version'}]
    assert body.closed


@pytest.mark.parametrize('uri',['https://example.com/model.pt','s3://bucket','s3://bucket/model.zip','s3://bad bucket/model.pt'])
def test_s3_rejects_invalid_locations(uri):
    with pytest.raises(ValueError): pt_view.inspect_s3(uri)


def test_s3_size_limit_rejects_before_downloading(monkeypatch):
    from ppe_pipeline_api import storage
    monkeypatch.setattr(storage.s3,'head_object',lambda **kw:{'ContentLength':pt_view.MAX_FILE+1})
    monkeypatch.setattr(storage.s3,'get_object',lambda **kw:pytest.fail('Must not download oversized files'))
    with pytest.raises(ValueError,match='512 MB'):pt_view.inspect_s3('s3://bucket/model.pt')


def test_s3_truncated_download_rejected(monkeypatch):
    from ppe_pipeline_api import storage
    body=io.BytesIO(b'short')
    monkeypatch.setattr(storage.s3,'head_object',lambda **kw:{'ContentLength':20,'ETag':'tag'})
    monkeypatch.setattr(storage.s3,'get_object',lambda **kw:{'Body':body})
    with pytest.raises(ValueError,match='incomplete'):pt_view.inspect_s3('s3://bucket/model.pt')
    assert body.closed


def test_s3_browser_filters_files_and_preserves_pagination(monkeypatch):
    from ppe_pipeline_api import storage
    calls=[]
    def listing(**kw):
        calls.append(kw)
        return {'CommonPrefixes':[{'Prefix':'models/sub/'}], 'Contents':[
            {'Key':'models/Epoch1.pt','Size':123},{'Key':'models/other.json','Size':20}],
            'NextContinuationToken':'next'}
    monkeypatch.setattr(storage.s3,'list_objects_v2',listing)
    result=pt_view.list_s3_checkpoints('bucket','models/','first')
    assert result['folders']==['models/sub/'] and result['next_token']=='next'
    assert result['files']==[{'key':'models/Epoch1.pt','size_bytes':123,'uri':'s3://bucket/models/Epoch1.pt'}]
    assert calls[0]['ContinuationToken']=='first' and calls[0]['Delimiter']=='/'


def test_s3_routes_require_auth_and_report_access_denied(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from botocore.exceptions import ClientError
    from ppe_pipeline_api.auth import require_session
    from ppe_pipeline_api.routers import track2_pt_view as route
    app=FastAPI();app.include_router(route.router)
    client=TestClient(app)
    assert client.get('/s3?bucket=bucket').status_code in (401,403)
    assert client.post('/s3',json={'uri':'s3://bucket/model.pt'}).status_code in (401,403)
    app.dependency_overrides[require_session]=lambda:{}
    def denied(*a):raise ClientError({'Error':{'Code':'AccessDenied'}},'GetObject')
    monkeypatch.setattr(pt_view,'inspect_s3',denied)
    response=client.post('/s3',json={'uri':'s3://bucket/model.pt'})
    assert response.status_code==403 and 'permission' in response.json()['detail']
