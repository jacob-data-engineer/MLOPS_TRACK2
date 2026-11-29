"""Bounded streaming downloads with measured transfer progress.

Short-lived, single-use tickets let the browser download directly to disk on
HTTP deployments too. Only authenticated requests can mint or inspect tickets.
No ZIP is buffered in memory; progress measures bytes handed to the browser,
not whether its download manager has finished saving to disk.
"""
import secrets
import threading
import time
from urllib.parse import quote

from fastapi.responses import StreamingResponse
from . import catalog_view as cv

_tickets = {}
_lock = threading.Lock()


def create(export_id):
    rows = cv._rows('SELECT zip_uri, label, state FROM exports WHERE id = %s', (export_id,))
    if not rows or rows[0]['state'] not in ('ready', 'partial') or not rows[0]['zip_uri']:
        raise ValueError('That ZIP is not ready to download.')
    bucket, key = cv._split_uri(rows[0]['zip_uri'])
    head = cv.storage.s3.head_object(Bucket=bucket, Key=key)
    with _lock:
        for token, item in list(_tickets.items()):
            if time.monotonic() - item['updated'] > (60 if item['state'] == 'pending' else 3600):
                del _tickets[token]
        if sum(t['state'] in ('pending', 'downloading') for t in _tickets.values()) >= 4:
            raise ValueError('Four downloads are already active. Finish or cancel one first.')
        token = secrets.token_urlsafe(32)
        _tickets[token] = dict(bucket=bucket, key=key, etag=head['ETag'],
                               filename=rows[0]['label'] + '.zip', total=int(head['ContentLength']),
                               transferred=0, state='pending', error='', updated=time.monotonic())
    return {'ticket': token, 'total': int(head['ContentLength'])}


def status(token):
    with _lock:
        item = _tickets.get(token)
        if not item:
            raise ValueError('Download progress expired. Start the download again.')
        if item['state'] == 'pending' and time.monotonic() - item['updated'] > 60:
            item.update(state='failed', error='Download did not start. Please retry.')
        return {k: item[k] for k in ('state', 'total', 'transferred', 'error')}


def cancel(token):
    with _lock:
        item = _tickets.get(token)
        if item and item['state'] in ('pending', 'downloading'):
            item['state'] = 'cancelled'
    return {'cancelled': True}


def stream(token):
    with _lock:
        item = _tickets.get(token)
        if not item or item['state'] != 'pending' or time.monotonic() - item['updated'] > 60:
            raise ValueError('Download link expired or already used. Start the download again.')
        item['state'] = 'downloading'
    try:
        response = cv.storage.s3.get_object(Bucket=item['bucket'], Key=item['key'], IfMatch=item['etag'])
    except Exception:
        item.update(state='failed', error='Could not read the ZIP from storage.')
        raise
    body = response['Body']

    def chunks():
        try:
            while item['state'] == 'downloading':
                data = body.read(1024 * 1024)
                if not data:
                    if item['transferred'] != item['total']:
                        raise IOError('Incomplete download')
                    item['state'] = 'transferred'
                    break
                yield data
                item['transferred'] += len(data)
                item['updated'] = time.monotonic()
        except GeneratorExit:
            item['state'] = 'cancelled'
            raise
        except Exception:
            item.update(state='failed', error='Download interrupted. Please retry.')
            raise
        finally:
            body.close()
            if item['state'] == 'downloading':
                item['state'] = 'cancelled'

    return StreamingResponse(chunks(), media_type='application/zip', headers={
        'Content-Length': str(item['total']),
        'Content-Disposition': "attachment; filename*=UTF-8''" + quote(item['filename'], safe=''),
        'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer'})
