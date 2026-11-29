"""Persisted completion watcher for experiment packages, independent of the UI."""
import hashlib
import re
import math
from .. import record_store, pull_control as pc
from ..data import catalog_view as cv
from ..training.export_schedules import package_options
from . import training_variants as variants

KEY = {'kind': 'experiment_auto_export', 'sort': 'v1'}
FINISHED = ('Completed', 'Completed with failures')


def read():
    return record_store.Table(pc.TABLE_NAME).get_item(Key=KEY).get('Item') or {**KEY, 'enabled': False}


def status():
    plan = dict(record_store.native_numbers(read()))
    latest = plan.get('last_result') or {}
    if latest.get('export_id'):
        jobs = cv._rows('SELECT id,state,destination_uri,error,stage,processed_files,total_files FROM exports WHERE id=%s', (latest['export_id'],))
        if jobs:
            plan['last_result'] = {**latest, **jobs[0]}
    return plan


@record_store.exclusive('experiment_auto_export')
def save(payload):
    if not record_store.enabled():
        raise ValueError('Automatic experiment packages require the persistent SQL worker.')
    previous = read()
    if payload.get('highest_ranked_only'):
        payload = {**payload, 'include_variants': True, 'include_baseline': True}
    if not payload['enabled']:
        plan = {**previous, **payload, **KEY, 'enabled': False}
    else:
        options = package_options(payload)
        bucket = payload['bucket'].strip()
        prefix = payload.get('prefix', '').strip('/')
        if not re.fullmatch(r'[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]', bucket):
            raise ValueError('Choose an S3 bucket for automatic exports.')
        if '..' in prefix.split('/'):
            raise ValueError('The export folder cannot contain parent path segments.')
        if not payload.get('include_variants', True) and not payload.get('include_baseline', True):
            raise ValueError('Select variants, the baseline, or both.')
        plan = {**previous, **payload, **KEY, 'bucket': bucket, 'prefix': prefix, 'package_options': options}
        if not previous.get('enabled'):
            plan['enabled_at'] = variants.now()
            plan['pending_on_enable'] = [r['id'] for r in variants.list_summaries()
                if r['state'] in ('Pending', 'Preparing', 'Training', 'Comparing')]
    record_store.Table(pc.TABLE_NAME).put_item(Item=plan)
    return status()


def eligible(run, plan):
    return run['state'] in FINISHED and (run['id'] in plan.get('pending_on_enable', [])
        or run['created_at'] >= plan['enabled_at'])


def export_id(ident):
    return hashlib.sha256(f'experiment-auto/{ident}'.encode()).hexdigest()[:24]


def highest_ranked(run, arns, metric):
    """Choose one winner from shared validation scores; never mix training scores."""
    if metric not in ('mAP50-95', 'mAP50', 'precision', 'recall', 'f1', 'accuracy'):
        raise ValueError('Choose a supported ranking metric.')
    rows = {row['id']: row for row in ((run.get('comparison') or {}).get('result') or {}).get('rows', [])}
    scores = {}
    for arn in arns:
        value = rows.get(arn, {}).get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'Waiting for a shared {metric} score for every available model.')
        scores[arn] = value
    if not scores:
        raise ValueError('Waiting for registered models.')
    return min(scores, key=lambda arn: (-scores[arn], arn != run.get('baseline_arn'), arn))


@record_store.exclusive('experiment_auto_export')
def check():
    if not record_store.enabled():
        return
    plan = read()
    if not plan.get('enabled'):
        return
    for run in reversed(variants.list_summaries()):
        if not eligible(run, plan):
            continue
        if cv._rows('SELECT id FROM exports WHERE id=%s', (export_id(run['id']),)):
            continue
        arns = [v['model_package_arn'] for v in run['variants']
                if plan.get('include_variants', True) and v['state'] == 'Succeeded' and v.get('model_package_arn')]
        if plan.get('include_baseline', True) and run.get('baseline_arn'):
            arns.append(run['baseline_arn'])
        try:
            if not arns or not run.get('run_number'):
                raise ValueError('Waiting for registered models and the run number.')
            if plan.get('highest_ranked_only'):
                arns = [highest_ranked(run, arns, plan.get('ranking_metric', 'mAP50-95'))]
            options = plan['package_options']
            job = cv.start_export('experiment', run['id'], destination='s3', bucket=plan['bucket'],
                prefix='/'.join(p for p in (plan.get('prefix', ''), f"run-{run['run_number']}") if p),
                model_package_arns=arns, idempotency_key=f"experiment-auto/{run['id']}", **options)
            result = {'run_number': run['run_number'], 'export_id': job['id'], 'state': job['state'],
                      'model_package_arns': arns, 'ranking_metric': plan.get('ranking_metric', 'mAP50-95')}
        except Exception as exc:
            result = {'run_number': run.get('run_number'), 'state': 'waiting', 'error': str(exc)[:500]}
        plan = {**plan, 'last_checked_at': variants.now(), 'last_result': result}
        record_store.Table(pc.TABLE_NAME).put_item(Item=plan)
        # One new package per tick. A broken run must not starve later runs.
        if result['state'] != 'waiting':
            return result
