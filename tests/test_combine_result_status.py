import pytest
from ppe_pipeline_api.chain import retrain_schedule as rs
from ppe_pipeline_api import data


def test_automatic_combine_publishes_result(monkeypatch):
    out = {'combined': {'store': 'central', 'copied': 3, 'already': 4, 'sources': {}},
           'decayed': {'folder': 'central_decay', 'files': 6, 'copied': 6, 'removed': 1}}
    written = []
    monkeypatch.setattr(rs, '_combine_and_decay', lambda *a, **kw: out)
    monkeypatch.setattr(data, 'save_combine_job', written.append)
    assert rs.combine_and_decay({}, for_run=True) == out
    assert written[-1]['new_in_store'] == 3
    assert written[-1]['trigger'] == 'training'
    assert written[-1]['ok'] and not written[-1]['running']
    assert written[-1]['finished_at']


def test_failed_automatic_combine_replaces_old_success(monkeypatch):
    written = []
    def fail(*a, **kw):
        raise ValueError('copy failed')
    monkeypatch.setattr(rs, '_combine_and_decay', fail)
    monkeypatch.setattr(data, 'save_combine_job', written.append)
    with pytest.raises(ValueError, match='copy failed'):
        rs.combine_and_decay({}, for_run=True)
    assert not written[-1]['ok']
    assert written[-1]['error'] == 'copy failed'


def test_card_prefers_new_worker_result_over_cached_manual_result(monkeypatch):
    monkeypatch.setattr(rs, '_combine_job', {'finished_at': '2026-11-26'})
    saved = {'finished_at': '2026-12-03', 'trigger': 'training'}
    monkeypatch.setattr(data, 'load_combine_job', lambda: saved)
    assert rs.combine_job() == saved
