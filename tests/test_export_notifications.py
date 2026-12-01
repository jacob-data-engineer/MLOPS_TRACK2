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


@pytest.mark.parametrize('format,zip_uri,destination_uri,label,expected', [
    ('zip', 's3://bucket/Test/run 97/result.zip', 's3://bucket/Test/',
     'ZIP file path', 's3://bucket/Test/run 97/result.zip'),
    ('folder', None, 's3://bucket/Test/run 97/',
     'Exported files folder', 's3://bucket/Test/run 97/'),
    ('zip', None, 's3://bucket/Test/result.zip',
     'ZIP file path', 's3://bucket/Test/result.zip'),
])
def test_completed_email_has_exact_export_path_and_console_link(monkeypatch, format, zip_uri, destination_uri, label, expected):
    from urllib.parse import parse_qs, urlparse
    sent = []
    monkeypatch.setattr(cv, '_rows', lambda *a: [dict(state='ready', label='Run 97',
        format=format, zip_uri=zip_uri, destination_uri=destination_uri, destination='s3')])
    monkeypatch.setattr(notify, 'publish', lambda *a: sent.append(a))
    cv._notify_export('id')
    body = sent[0][1]
    assert f'{label}: {expected}' in body
    link = next(line.removeprefix('Open in S3: ') for line in body.splitlines() if line.startswith('Open in S3: '))
    assert parse_qs(urlparse(link).query)['prefix'] == [expected.removeprefix('s3://bucket/')]
    assert 'local save location' not in body


def test_computer_download_email_does_not_invent_local_path(monkeypatch):
    sent = []
    monkeypatch.setattr(cv, '_rows', lambda *a: [dict(state='ready', label='Run 97',
        format='zip', zip_uri='s3://bucket/result.zip', destination='local')])
    monkeypatch.setattr(notify, 'publish', lambda *a: sent.append(a))
    cv._notify_export('id')
    assert 'ZIP file path: s3://bucket/result.zip' in sent[0][1]
    assert 'Your browser controls the local save location' in sent[0][1]


def test_failed_email_does_not_claim_planned_path_is_exported(monkeypatch):
    sent = []
    monkeypatch.setattr(cv, '_rows', lambda *a: [dict(state='failed', label='Run 97',
        format='folder', destination_uri='s3://bucket/planned/')])
    monkeypatch.setattr(notify, 'publish', lambda *a: sent.append(a))
    cv._notify_export('id')
    assert 'Planned export location: s3://bucket/planned/' in sent[0][1]
    assert 'Exported files folder:' not in sent[0][1]
    assert 'Open in S3:' not in sent[0][1]
