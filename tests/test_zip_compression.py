import io
import threading
import zipfile
from types import SimpleNamespace

import pytest
from ppe_pipeline_api.data import catalog_view as cv, zip_compression as zc
from test_catalog import _S3Zip


@pytest.mark.parametrize('mode', list(zc.LEVELS))
def test_actual_archive_compression_and_roundtrip(monkeypatch, mode):
    content = b'0 .5 .5 .1 .1\n' * 20000
    s3 = _S3Zip({('source', 'a.txt'): content})
    monkeypatch.setattr(cv.storage, 's3', s3)
    monkeypatch.setattr(cv, '_rows', lambda *a: [{'state': 'building'}])
    monkeypatch.setattr(cv, '_finish', lambda *a: None)
    slots = threading.BoundedSemaphore(1); slots.acquire()
    monkeypatch.setattr(cv, '_building', slots)
    entries = [('labels/a.txt', 's3://source/a.txt', {'role': 'label'})]
    cv._build('ziptest', 'run', 'r', 'run-1', entries, ['helmet'], 's3', 'dest', '', 'zip', None, mode)
    raw = s3.objects['dest', 'run-1-ziptest/run-1.zip']
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert archive.testzip() is None
        assert archive.read('labels/a.txt') == content
        for info in archive.infolist():
            assert info.compress_type == (zipfile.ZIP_STORED if mode == 'none' else zipfile.ZIP_DEFLATED)
        if mode != 'none':
            assert len(raw) < len(content) // 10


def test_sample_projection_uses_real_content_and_conditional_bounded_reads():
    content = b'label data\n' * 100000
    reads = []
    def get(**kw):
        reads.append(kw)
        assert kw['IfMatch'] == 'etag'
        start, end = map(int, kw['Range'][6:].split('-'))
        return {'Body': io.BytesIO(content[start:end+1])}
    s3 = SimpleNamespace(head_object=lambda **kw: {'ETag': 'etag', 'ContentLength': len(content)}, get_object=get)
    key = ('s3://b/a', '', '')
    result, files, size = zc.projections([('a.txt', key[0], {})], [key], {key: len(content)}, s3)
    assert files == 1 and size == 196608 and len(reads) == 3
    assert all(0 < value < len(content) // 10 for value in result.values())


def test_failed_sampling_does_not_invent_savings():
    key = ('s3://b/a', '', '')
    result, _, _ = zc.projections([('a.pt', key[0], {})], [key], {key: 100}, SimpleNamespace())
    assert result is None


def test_invalid_compression_rejected_before_export():
    with pytest.raises(ValueError, match='compression'):
        cv.start_export('run', 'r', destination='s3', bucket='bucket', format='zip', compression='invalid')
