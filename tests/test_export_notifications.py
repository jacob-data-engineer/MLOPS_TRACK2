import pytest

from ppe_pipeline_api import notify
from ppe_pipeline_api.data import catalog_view as cv


@pytest.mark.parametrize('state,result,events', [
    ('ready', 'completed', ['export_finished']),
    ('partial', 'incomplete', ['export_finished', 'error']),
    ('failed', 'failed', ['export_finished', 'error']),
    ('cancelled', 'stopped', ['export_finished']),
])
def test_terminal_export_notice(monkeypatch, state, result, events):
    sent = []
    monkeypatch.setattr(cv, '_rows', lambda *a: [dict(
        state=state, label='run-95-Epoch2', format='zip', zip_uri='s3://bucket/result.zip',
        files=42, bytes=1234, missing=1 if state == 'partial' else 0)])
    monkeypatch.setattr(notify, 'publish', lambda *a: sent.append(a))
    cv._notify_export('export-123')
    subject, body, kinds = sent[0]
    assert result in subject and 'run-95-Epoch2' in subject
    assert 's3://bucket/result.zip' in body and 'export-123' in body
    assert 'Files: 42' in body and 'Bytes: 1234' in body
    assert kinds == events


def test_start_and_nonterminal_notice(monkeypatch):
    sent = []
    monkeypatch.setattr(cv, '_rows', lambda *a: [dict(state='building', label='run-95')])
    monkeypatch.setattr(notify, 'publish', lambda *a: sent.append(a))
    cv._notify_export('id', started=True)
    cv._notify_export('id')
    assert len(sent) == 1 and sent[0][2] == ['export_started']


def test_notification_failure_does_not_fail_export(monkeypatch):
    def broken(*a):
        raise RuntimeError('notifications unavailable')
    monkeypatch.setattr(cv, '_rows', broken)
    cv._notify_export('id', started=True)


def test_export_subscription_choices_round_trip():
    choices = ['export_started', 'export_finished']
    assert notify.events_from_policy(notify.filter_policy(choices)) == choices
    assert all(event in notify.DEFAULT_EVENTS for event in choices)


def test_worker_sends_start_before_build_and_finish_after(monkeypatch):
    calls = []
    monkeypatch.setattr(cv, '_notify_export', lambda ident, **kw: calls.append('start' if kw else 'finish'))
    monkeypatch.setattr(cv, '_build', lambda *a: calls.append('build'))
    cv._run_export('id')
    assert calls == ['start', 'build', 'finish']
