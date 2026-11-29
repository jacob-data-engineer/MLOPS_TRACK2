import io
import asyncio
from types import SimpleNamespace
import pytest
from ppe_pipeline_api.data import export_download as ed


@pytest.fixture
def source(monkeypatch):
    ed._tickets.clear()
    data = b'zip-bytes' * 300000
    monkeypatch.setattr(ed.cv, '_rows', lambda *a: [{'zip_uri': 's3://b/file.zip', 'label': 'run-1', 'state': 'ready'}])
    monkeypatch.setattr(ed.cv.storage, 's3', SimpleNamespace(
        head_object=lambda **kw: {'ETag': 'etag', 'ContentLength': len(data)},
        get_object=lambda **kw: {'Body': io.BytesIO(data)}))
    return data


def test_stream_progress_and_single_use(source):
    ticket = ed.create('id')['ticket']
    assert ed.status(ticket)['state'] == 'pending'
    response = ed.stream(ticket)
    async def consume():
        chunks = []
        async for chunk in response.body_iterator:
            assert len(chunk) <= 1024*1024
            chunks.append(chunk)
        return b''.join(chunks)
    assert asyncio.run(consume()) == source
    assert ed.status(ticket)['transferred'] == len(source)
    assert ed.status(ticket)['state'] == 'transferred'
    with pytest.raises(ValueError, match='already used'):
        ed.stream(ticket)


def test_cancel_and_expiry(source):
    ticket = ed.create('id')['ticket']
    ed.cancel(ticket)
    with pytest.raises(ValueError): ed.stream(ticket)
    ticket = ed.create('id')['ticket']
    ed._tickets[ticket]['updated'] -= 61
    with pytest.raises(ValueError, match='expired'): ed.stream(ticket)


def test_unavailable_export_cannot_mint_ticket(monkeypatch):
    monkeypatch.setattr(ed.cv, '_rows', lambda *a: [])
    with pytest.raises(ValueError, match='not ready'): ed.create('bad')


def test_http_download_and_auth_boundary(source):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from ppe_pipeline_api.auth import require_session
    from ppe_pipeline_api.routers.track2_catalog import router
    app = FastAPI(); app.include_router(router)
    client = TestClient(app)
    assert client.post('/exports/id/transfer').status_code in (401, 403)
    app.dependency_overrides[require_session] = lambda: {}
    token = client.post('/exports/id/transfer').json()['ticket']
    app.dependency_overrides.clear()
    # Only a minted capability can be used without a bearer header.
    assert client.get('/transfers/invalid/file').status_code == 400
    response = client.get(f'/transfers/{token}/file')
    assert response.status_code == 200 and response.content == source
    assert response.headers['content-length'] == str(len(source))
    assert 'attachment' in response.headers['content-disposition']
    assert client.get(f'/transfers/{token}').status_code in (401, 403)
