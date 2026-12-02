"""Reading the catalog, and exporting from it (2026-10-29).

What the Data Catalog page shows: every training run (by run number) and
every dataset version and snapshot (by version number), the files each
used or holds, and exports of either as a zip.

An EXPORT is built in the background, inside AWS: every file is fetched
from S3 and streamed straight into a zip that is itself written to S3 in
64 MB parts -- a training set is gigabytes, too big for a request or for
the browser to assemble. The zip carries the training layout
(`images/<split>/`, `labels/<split>/`), a `data.yaml` when the class
names are known, and `manifest.csv` naming every file's source. A file
that can no longer be read is listed in the manifest as missing rather
than failing the whole export.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io
import json
import re
import threading
import time
import uuid
import zipfile
from urllib.parse import quote
from botocore.exceptions import ClientError
from concurrent.futures import ThreadPoolExecutor

from .. import pull_control as pc
from .. import storage
from . import catalog, catalog_metadata

PAGE = 100
#: Exports building at once. Each streams gigabytes; two is plenty.
_building = threading.BoundedSemaphore(2)
#: Bytes held before a part is sent. S3 parts must be >= 5 MB.
PART = 64 * 1024 * 1024
#: Files fetched in parallel while a zip is written.
FETCHERS = 16


def chronological_runs_sql(sql: str) -> str:
    """Read permanent display numbers, seeded chronologically once.

    The registry survives deletion; later runs always allocate a higher number.
    The original training_runs bigserial remains an internal legacy counter.
    """
    if not re.search(r"\btraining_runs\b", sql):
        return sql
    return """WITH chronological_training_runs AS (
        SELECT r.run_id,version_id,started_at,detector,execution_arn,
               model_package_arn,detail,status,submitted_at,ended_at,
               architecture,files_synced,record,
               coalesce(g.public_run_number,n.run_number) AS run_number
        FROM training_runs r LEFT JOIN run_number_registry n ON n.run_id=r.run_id
        LEFT JOIN training_run_groups g ON g.run_id=r.run_id
    ) """ + re.sub(r"\btraining_runs\b", "chronological_training_runs", sql)


def _rows(sql: str, params: tuple = ()) -> list[dict]:
    if re.search(r"\btraining_runs\b", sql):
        catalog.ensure_schema_once()
    conn = catalog.connect()
    try:
        cur = conn.cursor()
        cur.execute(chronological_runs_sql(sql), params)
        names = [d[0] for d in cur.description]
        return [dict(zip(names, row)) for row in cur.fetchall()]
    finally:
        conn.close()


def _iso(rows: list[dict]) -> list[dict]:
    for row in rows:
        for k, v in row.items():
            if isinstance(v, (_dt.datetime, _dt.date)):
                row[k] = v.isoformat()
    return rows


# --- browsing ---------------------------------------------------------------

def reserve_experiment_number(ident):
    """Reserve from the same permanent sequence as ordinary runs; never recycle."""
    catalog.ensure_schema_once()
    conn = catalog.connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(current_schema() || ':' || %s,0))", ('experiment-'+ident,))
        cur.execute("INSERT INTO run_number_registry(run_id) SELECT %s WHERE NOT EXISTS "
                    "(SELECT 1 FROM run_number_registry WHERE run_id=%s)", ('experiment-'+ident, 'experiment-'+ident))
        cur.execute("SELECT run_number FROM run_number_registry WHERE run_id=%s", ('experiment-'+ident,))
        number = cur.fetchone()[0]
        conn.commit()
        return number
    finally:
        conn.close()


def link_experiment_run(cur, run_id, number):
    """Bind a child before publication, in the queue's transaction. No new number."""
    cur.execute("INSERT INTO training_run_groups(run_id,public_run_number) VALUES (%s,%s) "
                "ON CONFLICT(run_id) DO UPDATE SET public_run_number=EXCLUDED.public_run_number",
                (run_id, number))


def run_numbers(run_ids: list[str]) -> dict[str, int]:
    """Global chronological numbers, independent of filtering and model version."""
    if not run_ids or not catalog.configured():
        return {}
    placeholders = ", ".join(["%s"] * len(run_ids))
    return {row["run_id"]: row["run_number"] for row in _rows(
        f"SELECT run_id, run_number FROM training_runs WHERE run_id IN ({placeholders})",
        tuple(run_ids))}

def dataset_picker(limit: int = 10, offset: int = 0) -> dict:
    """Page compact catalog columns, never deserialize full dataset manifests."""
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    rows = _iso(_rows(
        "SELECT id AS version_id, created_at, run_id, train_images, val_images, "
        "class_names AS classes, jsonb_build_object('store_uri', "
        "record->'central_recipe'->>'store_uri') AS central_recipe "
        "FROM dataset_versions WHERE kind='version' "
        "ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s", (limit + 1, offset)))
    more = len(rows) > limit
    rows = rows[:limit]
    numbers = run_numbers(list({r['run_id'] for r in rows if r.get('run_id')}))
    by_dataset = dataset_run_numbers([r['version_id'] for r in rows])
    return {'versions': [{**r, 'run_number': numbers.get(r.get('run_id')) or by_dataset.get(r['version_id'])} for r in rows],
            'next_offset': offset + limit if more else None}


def dataset_run_numbers(version_ids: list[str]) -> dict[str, int]:
    """Original training run for a dataset, independent of preparation IDs."""
    if not version_ids or not catalog.configured():
        return {}
    placeholders = ', '.join(['%s'] * len(version_ids))
    return {row['version_id']: row['run_number'] for row in _rows(
        f'SELECT version_id, min(run_number) AS run_number FROM training_runs '
        f'WHERE version_id IN ({placeholders}) GROUP BY version_id', tuple(version_ids))}


def runs_by_model() -> dict[str, dict]:
    """Which run produced each registered version, keyed on package ARN.

    For labelling a version with its run number. The training history
    would answer the same question, but every row of it carries the run's
    full file lists -- ~10 MB for sixty runs -- and a table that only needs
    "Run 58" sat on blanks until all of it arrived. This is one indexed
    read of compact run and dataset summaries."""
    if not catalog.configured():
        return {}
    rows = _iso(_rows(
        "SELECT r.model_package_arn, r.run_number, r.run_id, r.submitted_at, r.status,"
        " r.detector, r.version_id, v.version_number, v.kind AS version_kind,"
        " (SELECT count(*) FROM run_files f WHERE f.run_id = r.run_id AND f.kind = 'image') AS images"
        " FROM training_runs r LEFT JOIN dataset_versions v ON v.id = r.version_id"
        " WHERE r.model_package_arn IS NOT NULL"))
    return {row.pop("model_package_arn"): row for row in rows}


def _browse_filter(kind, search='', status='', from_date='', to_date=''):
    """WHERE clause + parameters for the catalog's run and version tables.
    Every value is a bound parameter; only column names (fixed here) are
    interpolated. Dates are calendar days in Singapore time, inclusive."""
    alias, date, state, fields = (('r', 'submitted_at', 'status',
                                   ['run_id', 'run_number', 'detector', 'architecture', 'version_id'])
                                  if kind == 'run' else
                                  ('v', 'created_at', 'state', ['id', 'version_number', 'class_names']))
    clauses, params = [], []
    if search.strip():
        clauses.append('(' + ' OR '.join(f'CAST({alias}.{field} AS text) ILIKE %s' for field in fields) + ')')
        params.extend(['%' + search.strip() + '%'] * len(fields))
    if status:
        clauses.append(f'{alias}.{state} ILIKE %s'); params.append(status)
    for value, op in ((from_date, '>='), (to_date, '<=')):
        if value:
            try:
                _dt.date.fromisoformat(value)
            except ValueError:
                raise ValueError(f"Use a date as YYYY-MM-DD, not {value!r}.") from None
            clauses.append(f"({alias}.{date} AT TIME ZONE 'Asia/Singapore')::date {op} %s::date")
            params.append(value)
    return (' WHERE ' + ' AND '.join(clauses) if clauses else ''), tuple(params)


def runs(limit: int = PAGE, offset: int = 0, **filters) -> dict:
    where, params = _browse_filter('run', **filters)
    total = _rows("SELECT count(*) AS n FROM training_runs r" + where, params)[0]["n"]
    rows = _rows(
        "SELECT r.run_number, r.run_id, r.submitted_at, r.ended_at, r.status, r.detector,"
        " r.architecture, r.version_id, v.version_number, v.kind AS version_kind,"
        " r.model_package_arn,"
        " (SELECT count(*) FROM run_files f WHERE f.run_id = r.run_id AND f.kind = 'image')"
        "   AS images"
        " FROM training_runs r LEFT JOIN dataset_versions v ON v.id = r.version_id"
        + where + " ORDER BY r.run_number DESC LIMIT %s OFFSET %s",
        params + (min(int(limit), 500), max(0, int(offset))))
    return {"total": total, "runs": _iso(rows)}


def versions(limit: int = PAGE, offset: int = 0, **filters) -> dict:
    where, params = _browse_filter('version', **filters)
    total = _rows("SELECT count(*) AS n FROM dataset_versions v" + where, params)[0]["n"]
    rows = _rows(
        "SELECT v.version_number, v.id, v.kind, v.created_at, v.state, v.train_images,"
        " v.val_images, v.class_names,"
        " (SELECT count(*) FROM dataset_members m WHERE m.version_id = v.id) AS members,"
        " (SELECT array_agg(r.run_number ORDER BY r.run_number) FROM training_runs r"
        "   WHERE r.version_id = v.id) AS runs"
        " FROM dataset_versions v" + where + " ORDER BY v.version_number DESC LIMIT %s OFFSET %s",
        params + (min(int(limit), 500), max(0, int(offset))))
    return {"total": total, "versions": _iso(rows)}


def _run_filter(run_id: str, split: str, role: str, kind: str) -> tuple[str, tuple]:
    where, params = ["run_id = %s"], [run_id]
    for column, value in (("split", split), ("role", role), ("kind", kind)):
        if value:
            where.append(f"{column} = %s")
            params.append(value)
    return " AND ".join(where), tuple(params)


def run_files(run_id: str, *, split: str = "", role: str = "", kind: str = "image",
              limit: int = PAGE, offset: int = 0) -> dict:
    where, params = _run_filter(run_id, split, role, kind)
    total = _rows(f"SELECT count(*) AS n FROM run_files WHERE {where}", params)[0]["n"]
    rows = _rows("SELECT COALESCE((SELECT CASE WHEN f.kind='label' THEN m.stored_label_uri ELSE m.stored_image_uri END "
                 "FROM dataset_members m JOIN training_runs r ON r.version_id=m.version_id "
                 "WHERE r.run_id=f.run_id AND (f.s3_uri=m.image_uri OR f.s3_uri=m.label_uri) LIMIT 1), f.s3_uri) AS uri, "
                 f"role, split, kind, folder FROM run_files f WHERE {where}"
                 " ORDER BY file_key LIMIT %s OFFSET %s",
                 params + (min(int(limit), 500), max(0, int(offset))))
    return {"total": total, "files": rows}


def version_files(version_id: str, *, split: str = "", limit: int = PAGE,
                  offset: int = 0) -> dict:
    where, params = "version_id = %s", (version_id,)
    if split:
        where, params = where + " AND split = %s", params + (split,)
    total = _rows(f"SELECT count(*) AS n FROM dataset_members WHERE {where}", params)[0]["n"]
    rows = _rows("SELECT COALESCE(stored_image_uri,image_uri) AS uri, COALESCE(stored_label_uri,label_uri) AS label_uri, split, included, reason, decay_weight,"
                 f" week FROM dataset_members WHERE {where}"
                 " ORDER BY image_uri LIMIT %s OFFSET %s",
                 params + (min(int(limit), 500), max(0, int(offset))))
    return {"total": total, "files": rows}


def file_list_csv(kind: str, ident: str) -> str:
    """Every file of a run or a version, as CSV -- the list without the
    bytes, for a spreadsheet or a script."""
    out = io.StringIO()
    writer = csv.writer(out)
    if kind == "run":
        writer.writerow(["s3_uri", "role", "split", "kind", "folder"])
        for r in _rows("SELECT s3_uri, role, split, kind, folder FROM run_files"
                       " WHERE run_id = %s ORDER BY file_key", (ident,)):
            writer.writerow([r["s3_uri"], r["role"], r["split"], r["kind"], r["folder"]])
    else:
        writer.writerow(["image_uri", "label_uri", "split", "included", "reason",
                         "decay_weight", "week"])
        for r in _rows("SELECT image_uri, label_uri, split, included, reason, decay_weight,"
                       " week FROM dataset_members WHERE version_id = %s ORDER BY image_uri",
                       (ident,)):
            writer.writerow([r["image_uri"], r["label_uri"], r["split"], r["included"],
                             r["reason"], r["decay_weight"], r["week"]])
    return out.getvalue()


# --- export ------------------------------------------------------------------

class _MultipartSink:
    """A write-only file that is an S3 multipart upload. No seek or tell:
    `zipfile` then writes a streaming zip (data descriptors), which is
    exactly what an upload in one pass needs."""

    def __init__(self, bucket: str, key: str):
        self.bucket, self.key = bucket, key
        self.upload = storage.s3.create_multipart_upload(
            Bucket=bucket, Key=key, ContentType="application/zip")["UploadId"]
        self.parts, self.buffer, self.size = [], bytearray(), 0

    def write(self, data) -> int:
        self.buffer += data
        self.size += len(data)
        if len(self.buffer) >= PART:
            self._send()
        return len(data)

    def flush(self) -> None:
        pass

    def _send(self) -> None:
        number = len(self.parts) + 1
        etag = storage.s3.upload_part(Bucket=self.bucket, Key=self.key, UploadId=self.upload,
                                      PartNumber=number, Body=bytes(self.buffer))["ETag"]
        self.parts.append({"PartNumber": number, "ETag": etag})
        self.buffer = bytearray()

    def finish(self) -> None:
        if self.buffer or not self.parts:
            self._send()
        storage.s3.complete_multipart_upload(Bucket=self.bucket, Key=self.key,
                                             UploadId=self.upload,
                                             MultipartUpload={"Parts": self.parts})

    def abort(self) -> None:
        try:
            storage.s3.abort_multipart_upload(Bucket=self.bucket, Key=self.key,
                                              UploadId=self.upload)
        except Exception:                                          # noqa: BLE001
            pass


def _split_uri(uri: str) -> tuple[str, str]:
    bucket, _, key = uri[5:].partition("/")
    return bucket, key


def _fetch(uri: str) -> bytes | None:
    got = _fetch_tagged(uri)
    return got[0] if got else None


def _fetch_tagged(uri: str) -> tuple[bytes, str] | None:
    """(bytes, ETag) of one object, or None when it is not there."""
    if not uri or not uri.startswith("s3://"):
        return None
    bucket, key = _split_uri(uri)
    try:
        got = storage.s3.get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "NotFound", "404"):
            return None
        raise
    return got["Body"].read(), str(got.get("ETag") or "").strip('"')


def _frozen(stored: str, original: str, expected_etag: str = '') -> tuple[bytes | None, str]:
    """The bytes a version was frozen with, and a note when they cannot be had.

    The stored copy FIRST (R1, independent UAT 2026-11-04): it is named by
    the ETag the file had at freeze, so it cannot change. Reading the
    original first protected a deleted file but not an overwritten one --
    an export of a frozen version came back "ready" holding the new bytes.
    The original is used only if the stored copy has itself gone AND the
    original still carries the frozen ETag."""
    if expected_etag:
        got = _fetch_tagged(stored)
        if got is None:
            return None, 'recorded central-store file is missing'
        if got[1] != expected_etag.strip('"'):
            return None, 'recorded central-store file changed'
        return got[0], ''
    body = _fetch(stored)
    if body is not None:
        return body, ""
    frozen_etag = stored.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    got = _fetch_tagged(original)
    if got is None:
        return None, "stored copy and original both missing"
    if got[1] != frozen_etag:
        return None, "original changed since freeze; stored copy missing"
    return got[0], ""


def _plan(kind: str, ident: str) -> tuple[list[tuple[str, str, dict]], dict | None, str]:
    if kind == 'experiment':
        from ..chain import training_variants as variants
        job = variants.public(variants.read(ident))
        version = job.get('working_dataset_version_id') or job.get('dataset_version_id')
        if not version:
            raise ValueError('This experiment has no preserved dataset yet.')
        entries, names, _ = _plan('version', version)
        return entries, names, f"run-{job.get('run_number') or ident}"

    """[(zip path, source uri, manifest row)], the class names, a label."""
    entries, taken = [], set()

    def unique(path: str, uri: str) -> str:
        """A path nothing else in the zip uses. A renamed image and its
        label get the SAME suffix -- taken from the image's address -- so
        they still pair after renaming."""
        if path not in taken:
            taken.add(path)
            return path
        image_uri = uri
        if "/labels/" in "/" + uri:
            head, _, tail = ("/" + uri).rpartition("/labels/")
            image_uri = f"{head}/images/{tail}"[1:]
        pair_key = image_uri.rsplit(".", 1)[0]
        stem, dot, ext = path.rpartition(".")
        path = f"{stem}_{hashlib.sha1(pair_key.encode()).hexdigest()[:8]}{dot}{ext}"
        taken.add(path)
        return path

    if kind == "run":
        run = _rows("SELECT run_number, version_id, record FROM training_runs WHERE run_id = %s", (ident,))
        if not run:
            raise ValueError(f"No run {ident}.")
        if (run[0].get("record") or {}).get("reproducibility") and run[0]["version_id"]:
            entries, names, _ = _plan("version", run[0]["version_id"])
            recipe = run[0]["record"]["reproducibility"]
            base = (recipe.get("pipeline_parameters") or {}).get("BaseModelUri")
            if base:
                path = "starting-model/" + base.rsplit("/", 1)[-1]
                entries.append((path, base, {"path": path, "source": base, "role": "base_model", "included": True}))
            return entries, names, f"run-{run[0]['run_number']}"
        names, stored = None, {}
        if run[0]["version_id"]:
            got = _rows("SELECT class_names FROM dataset_versions WHERE id = %s",
                        (run[0]["version_id"],))
            names = got[0]["class_names"] if got else None
            # The copies kept when the run's version was frozen, by original
            # address (R2, independent UAT 2026-11-04): a run export read
            # only the originals, so a run on a preserved version still lost
            # every file whose original had gone. A run file that is not a
            # member of the version (its evaluation set, say) has no copy and
            # is read from where it was, as before.
            catalog.ensure_schema_once()
            for m in _rows("SELECT image_uri, label_uri, stored_image_uri, stored_label_uri"
                           " FROM dataset_members WHERE version_id = %s", (run[0]["version_id"],)):
                if m["stored_image_uri"]:
                    stored[m["image_uri"]] = m["stored_image_uri"]
                if m["label_uri"] and m["stored_label_uri"]:
                    stored[m["label_uri"]] = m["stored_label_uri"]
        for f in _rows("SELECT s3_uri, role, split, kind FROM run_files WHERE run_id = %s"
                       " ORDER BY file_key", (ident,)):
            if not str(f["s3_uri"] or "").startswith("s3://"):
                raise ValueError("This run has incomplete file addresses. Repair its audit records before exporting.")
            leaf = f["s3_uri"].rsplit("/", 1)[-1]
            side = "eval/" if f["role"] == "eval" else ""
            sub = "images" if f["kind"] == "image" else "labels"
            path = unique(f"{side}{sub}/{f['split'] or 'train'}/{leaf}", f["s3_uri"])
            entries.append((path, f["s3_uri"], {"path": path, "source": f["s3_uri"],
                                                "role": f["role"], "split": f["split"],
                                                "stored": stored.get(f["s3_uri"], "")}))
        return entries, names, f"run-{run[0]['run_number']}"

    version = _rows("SELECT version_number, class_names, record FROM dataset_versions WHERE id = %s",
                    (ident,))
    if not version:
        raise ValueError(f"No dataset version {ident}.")
    expected = {}
    if (version[0].get('record') or {}).get('central_recipe'):
        from . import dataset_versions
        for member in dataset_versions.get(ident)['file_provenance']:
            for kind in ('image', 'label'):
                expected[member[f'central_{kind}']] = member[f'central_{kind}_etag']
    catalog.ensure_schema_once()
    for m in _rows("SELECT image_uri, label_uri, split, included, reason, decay_weight, week,"
                   " stored_image_uri, stored_label_uri"
                   " FROM dataset_members WHERE version_id = %s ORDER BY image_uri", (ident,)):
        row = {"split": m["split"], "included": m["included"], "reason": m["reason"],
               "decay_weight": m["decay_weight"], "week": m["week"],
               "stored": m["stored_image_uri"] or "",
               "stored_etag": expected.get(m["stored_image_uri"], '')}
        if not m["included"]:
            # Recorded in the manifest, not packed: it was not trained on.
            entries.append(("", m["image_uri"], {**row, "path": "", "source": m["image_uri"]}))
            continue
        leaf = m["image_uri"].rsplit("/", 1)[-1]
        path = unique(f"images/{m['split'] or 'train'}/{leaf}", m["image_uri"])
        entries.append((path, m["image_uri"], {**row, "path": path, "source": m["image_uri"]}))
        if m["label_uri"]:
            label_path = path.replace("images/", "labels/", 1).rsplit(".", 1)[0] + ".txt"
            entries.append((label_path, m["label_uri"],
                            {**row, "path": label_path, "source": m["label_uri"],
                             "stored": m["stored_label_uri"] or "",
                             "stored_etag": expected.get(m["stored_label_uri"], '')}))
    return entries, version[0]["class_names"], f"version-{version[0]['version_number']}"


def _numbered(names) -> dict:
    """Class names as {index: name}, whichever way they were recorded:
    `{"0": "helmet"}`, `["helmet", ...]` (index = position), or either of
    those as JSON text. {} when there are none."""
    if isinstance(names, str):
        try:
            names = json.loads(names)
        except ValueError:
            return {}
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        try:
            return {int(k): str(v) for k, v in names.items()}
        except (TypeError, ValueError):
            return {}
    return {}


def _export_bucket() -> tuple[str, str]:
    """Into the central store when one is set, else this app's bucket."""
    store = (pc.read_config().get("central_store") or {})
    bucket = str(store.get("bucket") or storage.BUCKET or "track2-s3")
    folder = str(store.get("folder") or "").strip("/")
    return bucket, f"{folder}/_exports" if folder else "_exports"


class _ExportStopped(Exception):
    pass


_stop_events: dict[str, threading.Event] = {}


def stop_export(export_id: str) -> dict:
    conn = catalog.connect()
    try:
        cur = conn.cursor()
        cur.execute("UPDATE exports SET state = 'stopping' WHERE id = %s AND state = 'building'", (export_id,))
        cur.execute("SELECT state FROM exports WHERE id = %s", (export_id,))
        row = cur.fetchone()
        conn.commit()
    finally:
        conn.close()
    if not row:
        raise ValueError("Export not found.")
    if row[0] == "stopping" and export_id in _stop_events:
        _stop_events[export_id].set()
    return {"id": export_id, "state": row[0]}


class _ObjectWriter:
    """Write actual files into a unique S3 export folder, in the ZIP layout."""

    def __init__(self, bucket: str, prefix: str):
        self.bucket, self.prefix, self.size = bucket, prefix, 0
        self.keys = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def writestr(self, path, body):
        if isinstance(path, zipfile.ZipInfo):
            path = path.filename
        if isinstance(body, str):
            body = body.encode("utf-8")
        storage.s3.put_object(Bucket=self.bucket, Key=f"{self.prefix}/{path}", Body=body)
        self.keys.append(f"{self.prefix}/{path}")
        self.size += len(body)


def _destination(destination: str, bucket: str, prefix: str) -> tuple[str, str]:
    if destination not in ("local", "s3"):
        raise ValueError("Choose local PC or S3 as the export destination.")
    if destination == "local":
        return _export_bucket()
    bucket, prefix = bucket.strip(), prefix.strip().strip("/")
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket):
        raise ValueError("Enter an S3 bucket name, without s3:// or a folder path.")
    if any(part in (".", "..") for part in prefix.split("/")) or "\\" in prefix or any(ord(c) < 32 for c in prefix):
        raise ValueError("Enter a valid S3 folder prefix, without dot segments or backslashes.")
    return bucket, prefix


def _build(export_id: str, kind: str, ident: str, label: str, entries: list, names,
           destination: str = "local", bucket: str = "", prefix: str = "", format: str | None = None,
           metadata: dict | None = None, compression: str = "none") -> None:
    sink = None
    output = None
    completed = False
    event = _stop_events.setdefault(export_id, threading.Event())
    checked = 0.0
    reported = 0.0
    total = sum(1 for entry in entries if entry[0])

    def progress(stage, processed, force=False):
        nonlocal reported
        if force or time.monotonic() - reported >= 2:
            _finish(export_id, "UPDATE exports SET stage=%s, processed_files=%s, total_files=%s, updated_at=now() "
                    "WHERE id=%s AND state='building'", (stage, processed, total, export_id))
            reported = time.monotonic()

    def check(force=False):
        nonlocal checked
        if event.is_set():
            raise _ExportStopped()
        if force or time.monotonic() - checked >= 1:
            rows = _rows("SELECT state FROM exports WHERE id = %s", (export_id,))
            if not rows or rows[0]["state"] != "building":
                event.set()
                raise _ExportStopped()
            checked = time.monotonic()

    def fetch(entry):
        if event.is_set():
            raise _ExportStopped()
        # A file kept in the central store at freeze is read from there
        # (UAT-01, R1); one frozen before that existed, from where it was.
        if entry[2].get("stored"):
            if entry[2].get('stored_etag'):
                return _frozen(entry[2]['stored'], entry[1], entry[2]['stored_etag'])
            return _frozen(entry[2]["stored"], entry[1])
        return _fetch(entry[1]), ""

    try:
        check(True)
        progress('Reading source files', 0, True)
        if not bucket:
            bucket, prefix = _export_bucket()
        folder = "/".join(p for p in (prefix, f"{label}-{export_id}") if p)
        key = f"{folder}/{label}.zip"
        format = format or ("zip" if destination == "local" else "folder")
        if format == "zip":
            sink = _MultipartSink(bucket, key)
            from .zip_compression import LEVELS, validate
            level = LEVELS[validate(compression)]
            output = zipfile.ZipFile(sink, "w", zipfile.ZIP_DEFLATED if level else zipfile.ZIP_STORED,
                                     compresslevel=level if level else None, allowZip64=True)
        else:
            output = _ObjectWriter(bucket, folder)
        manifest = io.StringIO()
        writer = csv.DictWriter(manifest, fieldnames=["path", "source", "role", "split",
                                                      "included", "reason", "decay_weight",
                                                      "week", "missing", "bytes", "sha256", "note"],
                                extrasaction="ignore")
        writer.writeheader()
        # Include unselected/excluded inventory before enriching the checkpoint.
        for path, uri, row in entries:
            if not path:
                writer.writerow(row)
        packed, missing = 0, 0
        with output as zf:
            wanted = [e for e in entries if e[0]]
            with ThreadPoolExecutor(max_workers=FETCHERS) as pool:
                for start in range(0, len(wanted), FETCHERS * 4):
                    check()
                    chunk = wanted[start:start + FETCHERS * 4]
                    for (path, uri, row), (body, note) in zip(chunk, pool.map(fetch, chunk)):
                        check()
                        if body is None:
                            if row.get("role") == "model":
                                raise ValueError("The requested checkpoint became unavailable during export.")
                            missing += 1
                            writer.writerow({**row, "missing": True, "note": note})
                            progress('Compressing and uploading ZIP' if format == 'zip' and compression != 'none' else 'Packing files', packed + missing)
                            continue
                        if metadata and row.get("role") == "model":
                            check(True)
                            model_metadata = metadata.get("models", {}).get(path.removeprefix("models/").removesuffix(".pt"), metadata)
                            body = catalog_metadata.embed(body, model_metadata, manifest.getvalue() if "File provenance" in model_metadata["groups"] else None)
                        if format == "zip":
                            info = zipfile.ZipInfo(path, date_time=(2026, 1, 1, 0, 0, 0))
                            zf.writestr(info, body, compress_type=zf.compression, compresslevel=level if level else None)
                        else:
                            zf.writestr(path, body)
                        packed += 1
                        progress('Compressing and uploading ZIP' if format == 'zip' and compression != 'none' else 'Packing files', packed + missing)
                        writer.writerow({**row, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()})
            numbered = _numbered(names)
            progress('Writing metadata and manifest', packed + missing, True)
            check(True)
            if numbered:
                lines = "\n".join(f"  {k}: {v}" for k, v in sorted(numbered.items()))
                val_path = "eval/images/val" if any(p.startswith("eval/images/val/") for p, _, _ in entries) else "images/val"
                zf.writestr("data.yaml", f"path: .\ntrain: images/train\nval: {val_path}\n"
                                         f"names:\n{lines}\n")
            else:
                zf.writestr("data.yaml", "path: .\ntrain: images/train\nval: images/val\nnames: {}\n# Class mapping was not recorded.\n")
            zf.writestr("manifest.csv", manifest.getvalue())
            if kind == "run":
                saved = _rows("SELECT record FROM training_runs WHERE run_id = %s", (ident,))
                recipe = (saved[0].get("record") or {}).get("reproducibility") if saved else None
                if recipe:
                    zf.writestr("training-recipe.json", catalog_metadata.dumps(catalog_metadata.clean(recipe)))
            if metadata:
                check(True)
                metadata["export_result"] = {"files_written": packed, "missing_files": missing,
                                             "completed_at": _dt.datetime.now(_dt.timezone.utc).isoformat()}
                zf.writestr("metadata.json", catalog_metadata.dumps(metadata))
                for model_label, model_metadata in metadata.get("models", {}).items():
                    zf.writestr(f"models/{model_label}-metadata.json", catalog_metadata.dumps(model_metadata))
                if "Evaluation" in metadata["groups"]:
                    zf.writestr("metrics.json", catalog_metadata.dumps(metadata["groups"]["Evaluation"]))
                if "Training history" in metadata["groups"]:
                    zf.writestr("training-history.json", catalog_metadata.dumps(metadata["groups"]["Training history"]))
                zf.writestr("README.txt", "Track2 export\nmetadata.json: recorded run/dataset information; unavailable fields are listed.\n"
                            "manifest.csv: source addresses, relative paths, missing files, byte sizes and SHA-256 checksums.\n"
                            "models/*.pt: a copy of the model with extra/track2_metadata.json and extra/track2_manifest.csv embedded.\n"
                            "The embedded manifest describes dataset files; the outer manifest includes the enriched model checksum.\n"
                            "Open metadata.json, the enriched .pt or this ZIP in the Data Catalog information viewer.\n"
                            "Only files selected for export and still available are included. Original model files are unchanged.\n")
        if sink:
            check(True)
            progress('Finalizing ZIP upload', packed + missing, True)
            sink.finish()
            completed = True
        check(True)
        state = "partial" if missing else "ready"
        saved = _finish(export_id, "UPDATE exports SET state = %s, finished_at = now(), zip_uri = %s,"
                           " bytes = %s, files = %s, missing = %s, destination_uri = %s,"
                           " stage = %s, processed_files = %s, updated_at = now()"
                           " WHERE id = %s AND state = 'building'",
                (state, f"s3://{bucket}/{key}" if sink else None,
                 sink.size if sink else output.size, packed, missing,
                 f"s3://{bucket}/{key}" if sink else f"s3://{bucket}/{folder}/",
                 "Finished with missing files" if missing else "Finished", packed + missing, export_id))
        if saved is False:
            raise _ExportStopped()
    except _ExportStopped:
        try:
            if sink:
                if completed:
                    storage.s3.delete_object(Bucket=bucket, Key=key)
                else:
                    storage.s3.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=sink.upload)
            elif isinstance(output, _ObjectWriter):
                for written_key in output.keys:
                    storage.s3.delete_object(Bucket=bucket, Key=written_key)
            _finish(export_id, "UPDATE exports SET state = 'cancelled', finished_at = now(), files = 0, bytes = 0, zip_uri = NULL,"
                               " stage = 'Stopped', updated_at = now() WHERE id = %s", (export_id,))
        except Exception as exc:
            _finish(export_id, "UPDATE exports SET state = 'failed', finished_at = now(), error = %s,"
                               " stage = 'Failed', updated_at = now() WHERE id = %s", (f"Stopped; cleanup failed: {exc}", export_id))
    except Exception as exc:                                       # noqa: BLE001
        if sink:
            sink.abort()
        _finish(export_id, "UPDATE exports SET state = 'failed', finished_at = now(), error = %s,"
                           " stage = 'Failed', updated_at = now()"
                           " WHERE id = %s", (f"{type(exc).__name__}: {exc}", export_id))
    finally:
        _stop_events.pop(export_id, None)
        _building.release()


def _finish(export_id: str, sql: str, params: tuple) -> bool | None:
    """Record how an export ended, on a FRESH connection: one held idle for
    a 40-minute build can be gone by the end, and the row would then say
    'building' for ever. Retried once; printed if it still fails."""
    for attempt in (1, 2):
        try:
            conn = catalog.connect()
            try:
                cur = conn.cursor()
                cur.execute(sql, params)
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()
        except Exception as exc:                                   # noqa: BLE001
            if attempt == 2:
                print(f"Export {export_id}: could not record its result: {exc}")


def reconcile_exports():
    """Close abandoned builds after ten minutes without an owner heartbeat.

    Never call a partial folder/ZIP complete or delete user data. The user may
    retry into the exporter's usual new unique destination.
    """
    catalog.ensure_schema_once()
    conn = catalog.connect()
    try:
        cur = conn.cursor()
        cur.execute("UPDATE exports SET state='failed', finished_at=now(), updated_at=now(), "
                    "stage='Interrupted; retry export', error=%s "
                    "WHERE state IN ('building','stopping') "
                    "AND COALESCE(updated_at, created_at) < now() - interval '10 minutes' RETURNING id",
                    ('Export worker stopped responding. Output may be incomplete; retry the export into a new destination.',))
        interrupted = cur.fetchall()
        conn.commit()
        for row in interrupted:
            _notify_export(row[0])
        return len(interrupted)
    finally:
        conn.close()


def _notify_export(export_id: str, *, started: bool = False):
    """Report persisted export state; email failures never fail an export."""
    try:
        from .. import notify
        rows = _rows("SELECT * FROM exports WHERE id = %s", (export_id,))
        if not rows:
            return
        row = rows[0]
        state = row['state']
        if not started and state not in ('ready', 'partial', 'failed', 'cancelled'):
            return
        result = 'started' if started else {'ready': 'completed', 'partial': 'incomplete',
                                          'failed': 'failed', 'cancelled': 'stopped'}[state]
        events = ['export_started' if started else 'export_finished']
        if not started and state in ('failed', 'partial'):
            events.append('error')
        export_format = row.get('format') or 'zip'
        location = (row.get('zip_uri') or row.get('destination_uri')) if export_format == 'zip' else row.get('destination_uri')
        lines = [f"Export {result}: {row['label']}", f"Export ID: {export_id}",
                 f"Format: {export_format}"]
        if not started and state in ('ready', 'partial'):
            label = 'ZIP file path' if export_format == 'zip' else 'Exported files folder'
            lines.append(f"{label}: {location or 'Not recorded'}")
            if location and location.startswith('s3://'):
                bucket, key = _split_uri(location)
                lines.append(f"Open in S3: https://s3.console.aws.amazon.com/s3/buckets/{quote(bucket, safe='')}?prefix={quote(key, safe='')}&showversions=false")
            if row.get('destination') == 'local':
                lines.append('Download the ZIP from the app. Your browser controls the local save location; it is not recorded by the server.')
        else:
            lines.append(f"Planned export location: {location or 'Pending'}")
        if not started:
            lines += [f"Files: {row.get('files') or 0}", f"Bytes: {row.get('bytes') or 0}",
                      f"Missing files: {row.get('missing') or 0}"]
            if state not in ('ready', 'partial'):
                lines.append('Output is not ready to use.')
        if row.get('error'):
            lines.append(f"Details: {row['error']}")
        notify.publish(f"Track2 export {result}: {row['label']}", '\n'.join(lines), events)
    except Exception as exc:
        print(f"Export {export_id}: notification failed: {exc}")


def _run_export(*args):
    """Keep ownership fresh even during a long download or S3 upload."""
    export_id = args[0]
    stopped = threading.Event()

    def heartbeat():
        while not stopped.wait(30):
            _finish(export_id, "UPDATE exports SET updated_at=now() WHERE id=%s "
                    "AND state IN ('building','stopping')", (export_id,))

    watcher = threading.Thread(target=heartbeat, name=f'export-heartbeat-{export_id}', daemon=True)
    watcher.start()
    try:
        _notify_export(export_id, started=True)
        _build(*args)
    finally:
        stopped.set()
        watcher.join(timeout=5)
        _notify_export(export_id)


def start_export(kind: str, ident: str, *, destination: str = "local",
                 bucket: str = "", prefix: str = "", format: str | None = None,
                 include_metadata: bool = False, include_images: bool = True, include_model: bool = False,
                 metadata_groups: list[str] | None = None, model_package_arn: str = "", model_package_arns: list[str] | None = None, compression: str = "none", idempotency_key: str = "") -> dict:
    """Start building a zip of a run or a dataset version. Returns at once;
    `exports()` shows its progress."""
    if kind not in ("run", "version", "experiment"):
        raise ValueError("Export a run or a dataset version.")
    export_id = hashlib.sha256(idempotency_key.encode()).hexdigest()[:24] if idempotency_key else uuid.uuid4().hex[:12]
    if idempotency_key:
        existing = _rows('SELECT id, label, state FROM exports WHERE id=%s', (export_id,))
        if existing:
            return existing[0]
    bucket, prefix = _destination(destination, bucket, prefix)
    format = format or ("zip" if destination == "local" else "folder")
    if format not in ("zip", "folder") or (destination == "local" and format != "zip"):
        raise ValueError("Choose ZIP for a local download, or ZIP / folder for S3.")
    from .zip_compression import validate
    compression = validate(compression) if format == "zip" else "none"
    catalog.ensure_schema_once()          # it writes schema-9 columns
    entries, names, label = _plan(kind, ident)
    from . import experiment_export
    if model_package_arns and kind != 'experiment':
        raise ValueError('Multiple checkpoints require an experiment export.')
    arns = model_package_arns or [model_package_arn]
    experiment = experiment_export.bundle(ident, arns) if kind == 'experiment' and model_package_arns else experiment_export.context(ident, model_package_arn) if kind == 'experiment' else None
    metadata = ((experiment_export.bundle_metadata(ident, arns) if model_package_arns else experiment_export.metadata(ident, model_package_arn)) if experiment else catalog_metadata.describe(kind, ident)) if include_metadata else None
    if experiment:
        label = experiment['label']
        checkpoint_uri = experiment['weights_uri']
        if include_model:
            if not checkpoint_uri.startswith('s3://') or not checkpoint_uri.endswith('.pt'):
                raise ValueError('The selected experiment checkpoint is unavailable.')
            source_bucket, source_key = _split_uri(checkpoint_uri)
            storage.s3.head_object(Bucket=source_bucket, Key=source_key)
    if not experiment and (model_package_arn or include_model):
        if kind != "run":
            raise ValueError("Select a training run to export a model.")
        saved = _rows("SELECT model_package_arn, record FROM training_runs WHERE run_id = %s", (ident,))
        if not saved or (model_package_arn and saved[0].get("model_package_arn") != model_package_arn):
            raise ValueError("The selected model does not match this training run. Refresh and select it again.")
        record = saved[0].get("record") or {}
        if isinstance(record, str):
            record = json.loads(record)
        checkpoint_uri = str(record.get("weights_uri") or "")
        if include_model:
            if not checkpoint_uri.startswith("s3://") or not checkpoint_uri.lower().endswith(".pt"):
                raise ValueError("No .pt checkpoint has been published for this run.")
            source_bucket, source_key = _split_uri(checkpoint_uri)
            try:
                storage.s3.head_object(Bucket=source_bucket, Key=source_key)
            except Exception as exc:
                raise ValueError("The selected checkpoint is missing or inaccessible; no export was started.") from exc
    if not include_images:
        entries = [("", uri, {**row, "included": False, "reason": "Not selected for export"}) for _, uri, row in entries]
    if include_model:
        checkpoints = experiment.get('members', [experiment]) if experiment else [{'label': label, 'weights_uri': checkpoint_uri}]
        for checkpoint in checkpoints:
            uri = checkpoint['weights_uri']
            if not uri.startswith('s3://') or not uri.lower().endswith('.pt'):
                raise ValueError('The selected experiment checkpoint is unavailable.')
            b, k = _split_uri(uri)
            storage.s3.head_object(Bucket=b, Key=k)
            path = f"models/{checkpoint['label']}.pt"
            entries.append((path, uri, {'path': path, 'source': uri, 'role': 'model', 'included': True}))
    if metadata:
        metadata["export_options"] = {"images": include_images, "model": include_model,
                                      "destination": destination, "format": format, "compression": compression,
                                      "checkpoint_embedding": "JSON and CSV stored inside the .pt archive; model tensors are unchanged"}
        metadata["export_options"]["model_package_arn"] = model_package_arn
    if metadata and metadata_groups is not None:
        options = metadata["export_options"]
        models = metadata.get('models')
        metadata = catalog_metadata.select_groups(metadata, metadata_groups)
        if models:
            metadata['models'] = {key: catalog_metadata.select_groups(value, metadata_groups) for key, value in models.items()}
        metadata["export_options"] = options
        if experiment:
            metadata['groups']['Experiment'] = (experiment_export.bundle_metadata(ident, arns) if model_package_arns else experiment_export.metadata(ident, model_package_arn))['groups']['Experiment']
    if not metadata and not any(path for path, _, _ in entries):
        raise ValueError("Nothing to export: no files are recorded for it.")
    if not _building.acquire(blocking=False):
        raise ValueError("Two exports are already building; try again when one finishes.")
    if metadata:
        metadata["export_id"] = export_id
    try:
        conn = catalog.connect()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO exports (id, version_id, run_id, label, state, files, destination, destination_uri, format, options, updated_at)"
                " VALUES (%s, %s, %s, %s, 'building', %s, %s, %s, %s, %s::jsonb, now()) ON CONFLICT (id) DO NOTHING",
                (export_id, experiment["dataset"] if experiment else ident if kind == "version" else None,
                 ident if kind == "run" else None, label,
                 sum(1 for path, _, _ in entries if path), destination,
                 f"s3://{bucket}/" + "/".join(p for p in (prefix, f"{label}-{export_id}") if p) + "/", format,
                 json.dumps({'compression': compression, 'include_metadata': include_metadata, 'include_images': include_images,
                             'include_model': include_model, 'metadata_groups': metadata_groups,
                             'experiment_id': ident if experiment else None, 'model_package_arns': model_package_arns, 'model_package_arn': model_package_arn})))
            conn.commit()
            if idempotency_key and cursor.rowcount == 0:
                existing = _rows('SELECT id, label, state FROM exports WHERE id=%s', (export_id,))[0]
                _building.release()
                return existing
        finally:
            conn.close()
    except Exception:
        _building.release()
        raise
    threading.Thread(target=_run_export, args=(export_id, kind, ident, label, entries, names, destination, bucket, prefix, format, metadata, compression),
                     name=f"export-{export_id}", daemon=True).start()
    return {"id": export_id, "label": label, "state": "building"}


def exports(limit: int = 50, run_id: str = "", version_id: str = "") -> list[dict]:
    """Newest first. `run_id` / `version_id` narrow it to one source
    record, so its latest export is found however many others came since."""
    # The progress and options columns are schema 9. In PostgreSQL mode
    # nothing else migrates before this is read, and the listing failed
    # outright on the first deploy that added them.
    catalog.ensure_schema_once()
    where, params = "", ()
    if run_id:
        where, params = " WHERE run_id = %s", (run_id,)
    elif version_id:
        where, params = " WHERE version_id = %s", (version_id,)
    return _iso(_rows("SELECT id, label, version_id, run_id, state, created_at, finished_at,"
                      " bytes, files, missing, error, destination, destination_uri, format,"
                      " processed_files, total_files, stage, updated_at, options FROM exports"
                      + where + " ORDER BY created_at DESC LIMIT %s", params + (min(int(limit), 200),)))


def dataset_availability(kind: str, ident: str) -> dict:
    """Read-only: could this record's dataset be rebuilt exactly?

    Checks the SQL membership against the version's recorded counts, then
    every preserved central-store image and label against its recorded
    ETag. Copies, queues, changes and deletes NOTHING -- `verify_*` only
    read. Model-class compatibility is not checked here; queueing checks it.

    States: ready | unavailable (files missing or changed, or the SQL list
    incomplete) | legacy (no permanent recipe to check) | check_failed (the
    check itself could not finish -- access or network -- which says nothing
    about whether the files are there).
    """
    from . import central_recipe, dataset_versions, prepared_training
    if kind == 'experiment':
        from ..chain import training_variants
        job = training_variants.read(ident)
        version = job.get('working_dataset_version_id') or job.get('dataset_version_id')
        if not version:
            raise ValueError('This experiment has no preserved dataset yet.')
        return dataset_availability('version', version)
    if kind not in ('run', 'version'):
        raise ValueError('Choose a run or dataset version.')
    checked_at = _dt.datetime.now(_dt.timezone.utc).isoformat()
    out = {'kind': kind, 'id': ident, 'checked_at': checked_at}
    note = ' Model class compatibility is checked separately, when a run is queued.'

    def failed(exc, where):
        if isinstance(exc, ClientError):
            code = exc.response.get('Error', {}).get('Code', '')
            reason = (f'access was refused ({code})' if code in ('AccessDenied', '403', 'Forbidden')
                      else f'S3 answered {code or type(exc).__name__}')
        else:
            reason = f'{type(exc).__name__}: {exc}'
        return {**out, 'state': 'check_failed',
                'detail': f'Could not finish checking {where}: {reason}. This is an access or '
                          'network problem, not evidence that files are missing. Retry.'}

    try:
        version_id = ident
        if kind == 'run':
            rows = _rows('SELECT version_id FROM training_runs WHERE run_id = %s', (ident,))
            if not rows:
                raise ValueError('Run not found.')
            version_id = rows[0].get('version_id')
        if not version_id:
            return {**out, 'state': 'legacy',
                    'detail': 'No saved dataset version is linked to this run, so there is nothing to rebuild from.'}
    except ValueError:
        raise
    except Exception as exc:                                       # noqa: BLE001
        return failed(exc, 'the catalog record')
    try:
        version = dataset_versions.get(version_id)
    except ValueError as exc:
        # The run names a version that is no longer recorded.
        return {**out, 'version_id': version_id, 'state': 'unavailable', 'problem': 'version',
                'detail': str(exc)}
    except Exception as exc:                                       # noqa: BLE001
        return failed(exc, 'the dataset version')
    out.update(version_id=version_id, version_number=version.get('version_number'),
               train_images=version.get('train_images'), val_images=version.get('val_images'))
    if not version.get('central_recipe'):
        return {**out, 'state': 'legacy',
                'detail': 'This record was frozen before files were preserved in the central store, '
                          'so it has no permanent recipe to rebuild from.'}
    try:
        prepared_training.verify_members(version)
    except ValueError as exc:
        return {**out, 'state': 'unavailable', 'problem': 'sql_membership', 'detail': f'{exc}{note}'}
    except Exception as exc:                                       # noqa: BLE001
        return failed(exc, 'the SQL file list')
    try:
        central_recipe.verify_central(version)
    except ValueError as exc:
        return {**out, 'state': 'unavailable', 'problem': 'files', 'detail': f'{exc}{note}'}
    except Exception as exc:                                       # noqa: BLE001
        return failed(exc, 'the preserved files')
    return {**out, 'state': 'ready',
            'detail': 'SQL membership and every preserved image and label match their recorded '
                      f'identity and ETag.{note}'}


def download_url(export_id: str) -> str:
    rows = _rows("SELECT zip_uri, label, state FROM exports WHERE id = %s", (export_id,))
    if not rows or rows[0]["state"] not in ("ready", "partial") or not rows[0]["zip_uri"]:
        raise ValueError("That export is not ready.")
    bucket, key = _split_uri(rows[0]["zip_uri"])
    return storage.s3.generate_presigned_url(
        "get_object", ExpiresIn=3600,
        Params={"Bucket": bucket, "Key": key,
                "ResponseContentDisposition": f'attachment; filename="{rows[0]["label"]}.zip"'})


def export_run_weights(run_id: str, *, destination: str = "local", bucket: str = "", prefix: str = "",
                       metadata_groups: list[str] | None = None) -> dict:
    """Export this run's published checkpoint, without loading a PyTorch pickle."""
    rows = _rows("SELECT run_number, record FROM training_runs WHERE run_id = %s", (run_id,))
    if not rows:
        raise ValueError("Run not found.")
    record = rows[0]["record"] or {}
    if isinstance(record, str):
        record = json.loads(record)
    uri = str(record.get("weights_uri") or "")
    if not uri.startswith("s3://") or not uri.lower().endswith(".pt"):
        raise ValueError("No .pt checkpoint has been published for this run yet.")
    source_bucket, source_key = _split_uri(uri)
    storage.s3.head_object(Bucket=source_bucket, Key=source_key)
    filename = f"run-{rows[0]['run_number']}.pt"
    if metadata_groups:
        metadata = catalog_metadata.select_groups(catalog_metadata.describe("run", run_id), metadata_groups)
        manifest = None
        if "File provenance" in metadata_groups:
            entries, _, _ = _plan("run", run_id)
            out = io.StringIO()
            writer = csv.DictWriter(out, fieldnames=["path", "source", "role", "split", "included", "reason"], extrasaction="ignore")
            writer.writeheader()
            for _, _, row in entries:
                writer.writerow(row)
            manifest = out.getvalue()
            metadata["groups"]["File provenance"]["checksums"] = "Not calculated: dataset files are not fetched for a model-only export."
        body = _fetch(uri)
        if body is None:
            raise ValueError("The published checkpoint file is missing.")
        body = catalog_metadata.embed(body, metadata, manifest)
        bucket, prefix = _destination(destination, bucket, prefix)
        key = "/".join(p for p in (prefix, f"run-{rows[0]['run_number']}-{uuid.uuid4().hex[:12]}", filename) if p)
        storage.s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/octet-stream")
        if destination == "local":
            return {"url": storage.s3.generate_presigned_url("get_object", ExpiresIn=3600,
                    Params={"Bucket": bucket, "Key": key, "ResponseContentDisposition": f'attachment; filename="{filename}"'})}
        return {"uri": f"s3://{bucket}/{key}"}
    if destination == "local":
        return {"url": storage.s3.generate_presigned_url(
            "get_object", ExpiresIn=3600, Params={"Bucket": source_bucket, "Key": source_key,
            "ResponseContentDisposition": f'attachment; filename="{filename}"'})}
    bucket, prefix = _destination(destination, bucket, prefix)
    key = "/".join(p for p in (prefix, f"run-{rows[0]['run_number']}-{uuid.uuid4().hex[:12]}", filename) if p)
    storage.s3.copy({"Bucket": source_bucket, "Key": source_key}, bucket, key)
    return {"uri": f"s3://{bucket}/{key}"}


def summary_json(value) -> str:
    return json.dumps(value, default=str)


def export_metadata(kind: str, ident: str, *, destination="local", bucket="", prefix="", metadata_groups=None):
    metadata = catalog_metadata.describe(kind, ident)
    if metadata_groups is not None:
        models = metadata.get('models')
        metadata = catalog_metadata.select_groups(metadata, metadata_groups)
        if models:
            metadata['models'] = {key: catalog_metadata.select_groups(value, metadata_groups) for key, value in models.items()}
    bucket, prefix = _destination(destination, bucket, prefix)
    filename = metadata["label"] + "-metadata.json"
    key = "/".join(p for p in (prefix, metadata["label"] + "-" + uuid.uuid4().hex[:12], filename) if p)
    storage.s3.put_object(Bucket=bucket, Key=key, Body=catalog_metadata.dumps(metadata).encode("utf-8"), ContentType="application/json")
    if destination == "s3":
        return {"uri": f"s3://{bucket}/{key}"}
    return {"url": storage.s3.generate_presigned_url("get_object", ExpiresIn=3600, Params={"Bucket": bucket, "Key": key,
                  "ResponseContentDisposition": f'attachment; filename="{filename}"'})}
