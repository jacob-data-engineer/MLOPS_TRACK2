import asyncio
import json
import threading
import time
from fastapi import FastAPI
from fastapi.testclient import TestClient
from ppe_pipeline_api.auth import require_session
from ppe_pipeline_api.routers.track2_catalog import router
from ppe_pipeline_api.data import export_review_stream as stream


def test_progress_endpoint_auth_and_measured_percentages(monkeypatch):
    captured = {}
    def estimate(**kwargs):
        captured.update(kwargs)
        kwargs['progress']('Checking source files', 25, 100)
        kwargs['progress']('Sampling ZIP compression', 1, 4)
        kwargs['progress']('Review complete', 1, 1)
        return {'estimated_bytes': 123}
    monkeypatch.setattr(stream.export_estimate, 'estimate', estimate)
    app = FastAPI(); app.include_router(router)
    client = TestClient(app)
    payload = {'kind':'run','id':'r','compression':'maximum'}
    assert client.post('/exports/estimate/progress', json=payload).status_code in (401,403)
    app.dependency_overrides[require_session] = lambda: {}
    response = client.post('/exports/estimate/progress', json=payload)
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert [e['percent'] for e in events if e['type']=='progress'] == [25,25,100]
    assert events[-1] == {'type':'complete','result':{'estimated_bytes':123}}
    assert captured['ident']=='r' and captured['compression']=='maximum'


def test_cancel_stops_review_worker(monkeypatch):
    ended = threading.Event()
    def estimate(**kwargs):
        try:
            for i in range(1000):
                kwargs['progress']('Checking files', i, 1000)
                time.sleep(.01)
        finally:
            ended.set()
    monkeypatch.setattr(stream.export_estimate,'estimate',estimate)
    async def cancel():
        response=stream.review_response({})
        await anext(response.body_iterator)
        await response.body_iterator.aclose()
    asyncio.run(cancel())
    assert ended.wait(1), 'Disconnected review must stop background work'


def test_review_error_is_streamed_without_export(monkeypatch):
    def fail(**kwargs): raise ValueError('Unavailable checkpoint')
    monkeypatch.setattr(stream.export_estimate,'estimate',fail)
    async def collect():
        return [json.loads(line) async for line in stream.review_response({}).body_iterator]
    assert asyncio.run(collect()) == [{'type':'error','detail':'Unavailable checkpoint'}]
