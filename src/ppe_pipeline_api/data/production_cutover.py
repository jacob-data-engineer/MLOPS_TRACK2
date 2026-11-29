"""Verified one-time clone of idle development records into isolated production.

No S3 objects are moved. Existing production public/DynamoDB data is retained.
Copied automation is paused; its pre-pause values remain in the clone receipt.
"""
import json
import os
import re
from . import catalog

def paused_item(item):
    """Pause copied automation without changing paths, parameters or history."""
    item = dict(item)
    kind = item.get('kind')
    if kind == 'config':
        config = json.loads(item.get('body') or '{}')
        config['mode'] = 'off'
        config['retrain_schedule'] = {**config.get('retrain_schedule', {}), 'trigger':'off', 'enabled':False, 'follow_pull':False}
        config['queue_after_pull'] = {**config.get('queue_after_pull', {}), 'enabled':False}
        config['dataset_assemble'] = {**config.get('dataset_assemble', {}), 'run':'manual'}
        item['body'] = json.dumps(config)
    elif kind in ('metrics_auto_export','metrics_export_schedule'):
        plan = json.loads(item.get('body') or '{}')
        plan['enabled'] = False
        item['body'] = json.dumps(plan)
    elif kind == 'experiment_auto_export':
        item['enabled'] = False
    return item


def verify_restored_clone():
    """Verify a restored schema with source writers stopped, then pause automation."""
    os.environ['CATALOG_SCHEMA'] = 'track2_prod'
    conn = catalog.connect(timeout=900)
    try:
        cur = conn.cursor()
        cur.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ')
        cur.execute("SELECT pg_advisory_xact_lock(hashtextextended('track2_prod:bootstrap',0))")
        cur.execute("SELECT detail FROM backend_migrations WHERE name='dev_to_prod_clone'")
        if cur.fetchone():
            raise ValueError('Clone already finalized')
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='track2_dev' AND table_type='BASE TABLE' ORDER BY table_name")
        tables = [row[0] for row in cur.fetchall()]
        if not tables or any(not re.fullmatch(r'[a-z][a-z0-9_]*', t) for t in tables):
            raise ValueError('Unexpected source table names')
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='track2_prod' AND table_type='BASE TABLE'")
        if set(tables) != {row[0] for row in cur.fetchall()}:
            raise ValueError('Source and target tables differ')
        cur.execute("SELECT count(*) FROM track2_dev.exports WHERE state IN ('building','stopping')")
        if cur.fetchone()[0]:raise ValueError('Wait for dev exports to finish')
        cur.execute("SELECT count(*) FROM track2_dev.training_runs WHERE status IN ('InProgress','Executing','Queued','Stopping')")
        if cur.fetchone()[0]:raise ValueError('Wait for dev training to finish')
        counts = {}
        for table in tables:
            cur.execute(f'SELECT count(*) FROM {table}')
            counts[table] = cur.fetchone()[0]
            cur.execute("SELECT a.attname FROM pg_index i JOIN pg_attribute a ON a.attrelid=i.indrelid AND a.attnum=ANY(i.indkey) WHERE i.indrelid=%s::regclass AND i.indisprimary ORDER BY a.attnum", ('track2_dev.'+table,))
            keys = [row[0] for row in cur.fetchall()]
            if not keys:
                cur.execute('''SELECT array_agg(a.attname ORDER BY k.n)
                    FROM pg_index i
                    JOIN LATERAL unnest(i.indkey) WITH ORDINALITY k(attnum,n) ON k.n<=i.indnkeyatts
                    JOIN pg_attribute a ON a.attrelid=i.indrelid AND a.attnum=k.attnum
                    WHERE i.indrelid=%s::regclass AND i.indisunique AND i.indisvalid
                      AND i.indpred IS NULL AND i.indexprs IS NULL
                    GROUP BY i.indexrelid HAVING bool_and(a.attnotnull) LIMIT 1''', ('track2_dev.'+table,))
                unique = cur.fetchone()
                keys = list(unique[0]) if unique else []
            if keys:
                join = ' AND '.join(f's."{k}"=d."{k}"' for k in keys)
                cur.execute(f'SELECT count(*) FROM track2_dev.{table} s FULL JOIN {table} d ON {join} WHERE to_jsonb(s) IS DISTINCT FROM to_jsonb(d)')
            else:
                # Membership tables may use unique indexes rather than primary keys.
                # EXCEPT ALL also verifies duplicate multiplicity and NULL values.
                cur.execute(f'''SELECT count(*) FROM (
                    (SELECT * FROM track2_dev.{table} EXCEPT ALL SELECT * FROM {table})
                    UNION ALL
                    (SELECT * FROM {table} EXCEPT ALL SELECT * FROM track2_dev.{table})
                ) differences''')
            if cur.fetchone()[0]:raise RuntimeError(f'Payload mismatch: {table}')
            print(json.dumps({'verified':table,'rows':counts[table]}),flush=True)
        from ..record_store import plain, encode
        cur.execute("SELECT pk,sk,payload FROM records_pull_control WHERE pk IN ('config','metrics_auto_export','metrics_export_schedule','experiment_auto_export')")
        pauses = []
        for pk,sk,payload in cur.fetchall():
            original = plain(payload)
            paused = paused_item(original)
            if paused != original:
                pauses.append({'kind':pk,'sort':sk,'original':payload})
                cur.execute('UPDATE records_pull_control SET payload=%s::jsonb WHERE pk=%s AND sk=%s', (encode(paused),pk,sk))
        detail = {'source_schema':'track2_dev','counts':counts,'verified_payload_mismatches':0,'s3_paths':'unchanged','paused_automation':pauses}
        cur.execute("INSERT INTO backend_migrations(name,detail) VALUES ('dev_to_prod_clone',%s::jsonb)", (json.dumps(detail),))
        conn.commit()
        return {k:v for k,v in detail.items() if k!='paused_automation'} | {'paused_automation_count':len(pauses)}
    finally:
        conn.close()
