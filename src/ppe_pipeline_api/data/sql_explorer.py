"""The SQL tab: read-only queries against a Postgres database, answered as
a list of images (2026-10-28).

The databases are not this app's. They are private, each in its own VPC,
so the app cannot open a connection to them; it invokes a small query
Lambda placed inside each one's VPC (terraform/app/lambda_src/pg_query.py)
that logs in as `track2_readonly` and runs one statement in a read-only
transaction. This module only knows which function serves which database
and how to turn rows into images.

WHICH CELLS ARE IMAGES is decided from the values, not the column names:
the schema is somebody else's and can change. A cell is an image when it
is an `s3://` URI, an S3 https URL, or a path ending in an image
extension. The bucket and folder chosen on the tab then narrow that list.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import threading
import time
import copy
from functools import wraps
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import unquote, urlparse

import boto3

from .. import storage
from ..storage import IMAGE_EXTENSIONS, REGION

#: The databases on offer. `function` is the query Lambda inside that
#: database's VPC; `instance` is the RDS instance, for its status.
DATABASES = {
    "violation-review": {
        "label": "violation-review-postgres (violation_review)",
        "instance": "violation-review-postgres",
        "function": "track2-pg-query-violation-review",
    },
    "jpui-preview": {
        "label": "jpui-preview-crop-authority (violation_review_preview)",
        "instance": "jpui-preview-crop-authority",
        "function": "track2-pg-query-jpui-preview",
    },
}

_lambda = None
_rds = None


def _client(kind: str):
    global _lambda, _rds
    if kind == "lambda":
        _lambda = _lambda or boto3.client("lambda", region_name=REGION)
        return _lambda
    _rds = _rds or boto3.client("rds", region_name=REGION)
    return _rds


def _database(key: str) -> dict:
    if key not in DATABASES:
        raise ValueError(f"Unknown database {key!r}.")
    return DATABASES[key]


def databases() -> list[dict]:
    """Every database on offer, with whether it is running right now. A
    stopped one is still listed: it says so instead of vanishing."""
    out = []
    for key, db in DATABASES.items():
        try:
            status = _client("rds").describe_db_instances(
                DBInstanceIdentifier=db["instance"])["DBInstances"][0]["DBInstanceStatus"]
        except Exception as exc:                                    # noqa: BLE001
            # A refusal is not an unknown state: it means the SQL tab's
            # one-time setup (scripts/setup_sql_tab.sh) has not granted
            # this app `rds:DescribeDBInstances` yet. Say that.
            if "AccessDenied" in str(exc) or "not authorized" in str(exc):
                status = "not set up (scripts/setup_sql_tab.sh has not been run)"
            else:
                status = f"unknown ({type(exc).__name__})"
        out.append({"key": key, "label": db["label"], "status": status,
                    "available": status == "available"})
    return out


def set_running(key: str, run: bool) -> dict:
    """Start or stop one of the databases on offer, for the tab's buttons.

    Only the instances in DATABASES -- the name comes from that table,
    never from the request. Asking for the state it is already in, or
    already heading to, is answered rather than refused."""
    db = _database(key)
    rds = _client("rds")
    status = rds.describe_db_instances(
        DBInstanceIdentifier=db["instance"])["DBInstances"][0]["DBInstanceStatus"]
    if run and status in ("available", "starting"):
        return {"key": key, "status": status, "changed": False}
    if not run and status in ("stopped", "stopping"):
        return {"key": key, "status": status, "changed": False}
    if run and status != "stopped":
        raise ValueError(f"{db['label']} is {status}; it can only be started from stopped.")
    if not run and status != "available":
        raise ValueError(f"{db['label']} is {status}; it can only be stopped once available.")
    try:
        if run:
            rds.start_db_instance(DBInstanceIdentifier=db["instance"])
        else:
            rds.stop_db_instance(DBInstanceIdentifier=db["instance"])
    except Exception as exc:                                        # noqa: BLE001
        if "AccessDenied" in str(exc) or "not authorized" in str(exc):
            raise ValueError("This app is not allowed to start or stop the databases yet "
                             "(rds:StartDBInstance / rds:StopDBInstance).") from exc
        raise ValueError(f"Could not {'start' if run else 'stop'} it: {exc}") from exc
    return {"key": key, "status": "starting" if run else "stopping", "changed": True}


def _invoke(key: str, payload: dict) -> dict:
    db = _database(key)
    try:
        response = _client("lambda").invoke(
            FunctionName=db["function"], Payload=json.dumps(payload).encode())
    except Exception as exc:                                        # noqa: BLE001
        name = type(exc).__name__
        if "ResourceNotFound" in name or "ResourceNotFound" in str(exc):
            raise ValueError(f"The query function for {db['label']} is not set up yet.") from exc
        if "AccessDenied" in str(exc):
            raise ValueError("This app is not yet allowed to run the query function.") from exc
        raise ValueError(f"Could not reach the query function: {exc}") from exc
    body = json.loads(response["Payload"].read() or b"{}")
    if response.get("FunctionError"):
        message = body.get("errorMessage") or "the function failed"
        if "timed out" in message.lower():
            message = (f"No answer from {db['label']} -- it may be stopped or still "
                       "starting. Check its status in the list.")
        raise ValueError(message)
    if not body.get("ok"):
        raise ValueError(body.get("error") or "The query failed.")
    return body


def schema(key: str) -> list[dict]:
    """The tables and their columns, for the panel beside the editor."""
    return _invoke(key, {"action": "schema"})["tables"]


_S3_HTTPS = re.compile(
    r"^https?://(?:(?P<vhost>[^./]+)\.s3[.-][^/]*amazonaws\.com|s3[.-][^/]*amazonaws\.com/(?P<path>[^/]+))/(?P<key>.+)$")


def as_image(value) -> dict | None:
    """{bucket, key} when `value` names an image, else None. `bucket` is
    "" for a bare path, which carries no bucket of its own."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text.lower().split("?", 1)[0].endswith(IMAGE_EXTENSIONS):
        return None
    if text.startswith("s3://"):
        parsed = urlparse(text)
        return {"bucket": parsed.netloc, "key": parsed.path.lstrip("/")}
    match = _S3_HTTPS.match(text.split("?", 1)[0])
    if match:
        return {"bucket": match.group("vhost") or match.group("path"),
                "key": unquote(match.group("key"))}
    if "://" in text or " " in text:
        return None
    return {"bucket": "", "key": text.lstrip("/")}


#: A column with this name holds images by declaration: any `s3://` value
#: in it counts, extension or not. The cargo evidence frames are JPEGs
#: stored as `.../<id>/source`, which no extension test would find.
IMAGE_COLUMN = "image"


def images_from(columns: list[str], rows: list[list], *, bucket: str = "",
                folder: str = "") -> list[dict]:
    """The distinct images named anywhere in the rows, in row order,
    narrowed to `bucket` and `folder` when those are chosen.

    A bare path has no bucket of its own, so a chosen bucket keeps it --
    it is read as a key in that bucket. A chosen folder keeps keys
    beneath it."""
    folder = folder.strip("/")
    seen, found = set(), []
    for index, row in enumerate(rows):
        for column, value in zip(columns, row):
            image = as_image(value)
            if (not image and column == IMAGE_COLUMN and isinstance(value, str)
                    and value.startswith("s3://")):
                parsed = urlparse(value.strip())
                image = {"bucket": parsed.netloc, "key": parsed.path.lstrip("/")}
            if not image:
                continue
            if bucket and image["bucket"] and image["bucket"] != bucket:
                continue
            if folder and not image["key"].startswith(folder + "/"):
                continue
            where = image["bucket"] or bucket
            uri = f"s3://{where}/{image['key']}" if where else image["key"]
            if uri in seen:
                continue
            seen.add(uri)
            found.append({"uri": uri, "bucket": where, "key": image["key"],
                          "column": column, "row": index})
    return found


def label_catalog(images: list[dict]) -> list[dict]:
    """Actual label classes present across all selected images, not a taxonomy."""
    found = {}
    for image in images:
        in_frame = set()
        for box in (image.get("labels") or {}).get("boxes", []):
            name = box["name"]
            entry = found.setdefault(name, {"name": name, "class_id": box["cls"], "boxes": 0, "frames": 0})
            entry["boxes"] += 1
            in_frame.add(name)
        for name in in_frame:
            found[name]["frames"] += 1
    return sorted(found.values(), key=lambda entry: (entry["class_id"], entry["name"]))


def run(key: str, sql: str, *, bucket: str = "", folder: str = "") -> dict:
    out = _invoke(key, {"action": "query", "sql": sql})
    images = images_from(out["columns"], out["rows"], bucket=bucket, folder=folder)
    # A query that returns the boxes (the human-verified preset does) gets
    # its labels worked out once, here, for both the overlay and the pull.
    if all(c in out["columns"] for c in ("people", "width", "height")):
        for image in images:
            image["labels"] = frame_labels(dict(zip(out["columns"], out["rows"][image["row"]])))
    # When each frame was captured, for filing it into the week it belongs
    # to. Read once here so the preview, the pull and the sensor agree.
    for image in images:
        when = capture_moment(dict(zip(out["columns"], out["rows"][image["row"]])), image["key"])
        image["captured_at"] = when.isoformat() if when else ""
    return {"columns": out["columns"], "rows": out["rows"],
            "truncated": out.get("truncated", False), "images": images,
            "available_labels": label_catalog(images)}


# --- labels, from the boxes the review database holds (2026-10-29) ----------

#: The class numbering labels are written in: the same as the curated sets
#: under `label-curation/pipeline_v1`, so a pull can sit beside them in one
#: dataset without renumbering. Only helmet (0) and person (2) are drawn.
LABEL_NAMES = {0: "helmet", 1: "gloves", 2: "person", 3: "working_boots",
               4: "man_cage", 5: "safe_area"}
HELMET, PERSON = 0, 2


def _box(value) -> tuple | None:
    """(x1, y1, x2, y2) from `{x1, y1, x2, y2}` or `[x1, y1, x2, y2]`."""
    try:
        if isinstance(value, dict):
            box = tuple(float(value[k]) for k in ("x1", "y1", "x2", "y2"))
        elif isinstance(value, (list, tuple)) and len(value) == 4:
            box = tuple(float(v) for v in value)
        else:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    x1, y1, x2, y2 = box
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def frame_labels(row: dict) -> dict:
    """One frame's boxes, normalised to 0..1, and whether they are complete.

    Every kept person gets a `person` box. Each helmet-wearer (helmet class
    only) gets a `helmet` box: the one a person drew or accepted when the
    frame has one wearer, else the per-person correction or the detector's
    box at >= 0.5 (the query picks those as `auto`). A wearer left with no
    helmet box makes the frame INCOMPLETE: trained on, it would teach that
    the helmet is background, so a labelled pull leaves such frames out.
    """
    try:
        width, height = float(row.get("width") or 0), float(row.get("height") or 0)
    except (TypeError, ValueError):
        width = height = 0.0
    people = row.get("people") or []
    if isinstance(people, str):
        try:
            people = json.loads(people)
        except ValueError:
            people = []
    if width <= 0 or height <= 0:
        return {"boxes": [], "complete": False, "reason": "no frame size recorded"}
    drawn = _box(row.get("drawn_box"))
    wearers = [p for p in people if isinstance(p, dict) and p.get("wearing")]
    boxes, missing = [], 0
    for person in people:
        if not isinstance(person, dict):
            continue
        body = _box(person.get("person_box"))
        if body:
            boxes.append((PERSON, body))
        if person.get("wearing"):
            helmet = drawn if (drawn and len(wearers) == 1) else _box(person.get("auto"))
            if helmet:
                boxes.append((HELMET, helmet))
            else:
                missing += 1
    out = []
    for cls, (x1, y1, x2, y2) in boxes:
        x1, x2 = max(0.0, x1 / width), min(1.0, x2 / width)
        y1, y2 = max(0.0, y1 / height), min(1.0, y2 / height)
        if x2 > x1 and y2 > y1:
            out.append({"cls": cls, "name": LABEL_NAMES[cls],
                        "x1": round(x1, 6), "y1": round(y1, 6),
                        "x2": round(x2, 6), "y2": round(y2, 6)})
    reason = f"{missing} helmet box(es) missing" if missing else ""
    return {"boxes": out, "complete": not missing, "reason": reason,
            "width": int(width), "height": int(height)}


def yolo_text(labels: dict) -> str:
    """The boxes as a YOLO label file: `cls cx cy w h`, one per line."""
    lines = []
    for b in labels.get("boxes") or []:
        cx, cy = (b["x1"] + b["x2"]) / 2, (b["y1"] + b["y2"]) / 2
        lines.append(f"{b['cls']} {cx:.6f} {cy:.6f} {b['x2'] - b['x1']:.6f} {b['y2'] - b['y1']:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def data_yaml_text() -> str:
    """The folder's data.yaml: the only record of what the label numbers
    mean once the files leave this tab."""
    names = "\n".join(f"  {k}: {v}" for k, v in LABEL_NAMES.items())
    return ("# Pulled from the review database by the SQL tab. Class numbers match\n"
            "# label-curation/pipeline_v1; only helmet (0) and person (2) are labelled.\n"
            "path: .\ntrain: images/train\nval: images/val\nnames:\n" + names + "\n")


# --- previews: short-lived links the page can show as thumbnails ------------

#: Thumbnails signed per request. The page asks for one screenful at a time.
PREVIEW_LIMIT = 60
#: Long enough to look through a screenful, short enough not to be a share link.
PREVIEW_SECONDS = 900


def previews(uris: list[str]) -> list[dict]:
    """A signed GET link for each `s3://` image, for an <img>. Signing is
    local -- no S3 call -- so a screenful costs nothing.

    An image stored without an extension (the cargo `.../source` frames)
    is served as JPEG, which is what those are; S3 holds them as
    octet-stream."""
    out = []
    for uri in (uris or [])[:PREVIEW_LIMIT]:
        if not isinstance(uri, str) or not uri.startswith("s3://"):
            continue
        parsed = urlparse(uri)
        key = parsed.path.lstrip("/")
        params = {"Bucket": parsed.netloc, "Key": key}
        if "." not in key.rsplit("/", 1)[-1]:
            params["ResponseContentType"] = "image/jpeg"
        out.append({"uri": uri, "url": storage.s3.generate_presigned_url(
            "get_object", Params=params, ExpiresIn=PREVIEW_SECONDS)})
    return out


# --- ready-made: human-verified frames of one class (2026-10-29) -------------
#
# The review database's own rule for what may be trained on (the Retraining
# Readiness Flow): a frame passes only when every person kept in it has a
# HUMAN `violation` / `no_violation`. VLM-only verdicts, similarity prefills
# and auto-settled answers do not count. Built here rather than pasted, so
# the 80-line query cannot arrive cut short.

#: Where the review app copies the frames it judges; `image_key` is a key
#: in this bucket.
REVIEW_IMAGE_BUCKET = "safety-model-dataset-dev"
#: Which frames of a class: everything a human resolved, only those with a
#: usable helmet box, or only those whose box a person drew or accepted.
PRESET_SCOPES = ("resolved", "ready", "test")
#: The only class with a helmet-box step; the others stop at "resolved".
BOX_CLASS = "no_helmet"
_CLASS_NAME = re.compile(r"^[a-z0-9_]{1,64}$")


def classes(key: str) -> list[dict]:
    """Every class (hazard type) the review database has judged frames for,
    with how many frames each -- read live, so a new class appears without
    a change here."""
    out = _invoke(key, {"action": "query", "sql": (
        "SELECT data->>'hazard_type' AS class, count(DISTINCT case_key) AS frames "
        "FROM audit_rows WHERE data->>'hazard_type' IS NOT NULL "
        "GROUP BY 1 ORDER BY 2 DESC")})
    return [{"name": str(r[0]), "frames": int(r[1] or 0),
             "has_boxes": str(r[0]) == BOX_CLASS}
            for r in out["rows"] if r and r[0]]


def has_crop_verdicts(key: str) -> bool:
    """Probe the query connection's search path; never hide partial migrations."""
    out = _invoke(key, {"action": "query", "sql": (
        "SELECT to_regclass('crop_verdict_heads') IS NOT NULL, "
        "to_regclass('crop_verdict_events') IS NOT NULL")})
    heads, events = out["rows"][0]
    if heads != events:
        raise ValueError("Incomplete review database schema: crop verdict heads and events must both exist.")
    return bool(heads)


def _crop_heads_sql(enabled: bool) -> str:
    if not enabled:
        # An empty typed source lets legacy corrections/reviews keep their
        # existing priority and human-only rules without inventing verdicts.
        return ("SELECT NULL::text AS case_key, NULL::text AS person, "
                "NULL::text AS verdict, NULL::text AS lane WHERE false")
    return """SELECT h.case_key, h.candidate_id AS person,
         e.current_verdict AS verdict, e.review_lane AS lane
  FROM crop_verdict_heads h JOIN crop_verdict_events e ON e.event_id = h.current_event_id
  WHERE e.actor_subject IS NOT NULL"""


def preset_sql(hazard: str, scope: str = "resolved", *, crop_verdicts: bool = True) -> str:
    """The human-verified frames of one class, with an `image` column.

    `scope` "ready" keeps frames whose helmet box is usable for training
    (drawn or accepted by a person, or a detector box >= 0.5 on every
    helmet-wearer); "test" keeps only person-drawn boxes, the test-grade
    ones. Both apply to the helmet class only -- the others have no box
    step yet.
    """
    if not _CLASS_NAME.match(hazard or ""):
        raise ValueError(f"Unknown class {hazard!r}.")
    if scope not in PRESET_SCOPES:
        raise ValueError(f"Unknown choice {scope!r}.")
    if scope != "resolved" and hazard != BOX_CLASS:
        raise ValueError(f"{hazard} has no helmet-box step; choose all human-resolved frames.")
    box = (f"CASE WHEN hb.case_key IS NOT NULL AND j.wearing <= 1 THEN 'human (test-grade)' "
           f"WHEN j.wearing_boxed = j.wearing THEN 'detector >= 0.5 (train only)' "
           f"ELSE 'missing' END") if hazard == BOX_CLASS else "'n/a'"
    keep = {"resolved": "", "ready": "WHERE helmet_box <> 'missing'",
            "test": "WHERE helmet_box = 'human (test-grade)'"}[scope]
    wearing = ("coalesce(an.verdict, 'no_violation') = 'no_violation'"
               if hazard == BOX_CLASS else "false")
    human_review = ("coalesce(r.data->>'review_origin', 'human') <> 'similarity_prefill' "
                    "AND coalesce(r.data->>'auto_settled', 'false') <> 'true'")
    return f"""SELECT * FROM (
WITH frames AS (
  SELECT a.case_key, min(a.data->>'image_key') AS image_key,
         array_agg(DISTINCT a.candidate_id) AS people
  FROM audit_rows a WHERE a.data->>'hazard_type' = '{hazard}'
  GROUP BY a.case_key
),
detector_box AS (
  SELECT case_key, candidate_id AS person,
         max((data->>'helmet_box_confidence')::float) AS confidence
  FROM audit_rows WHERE data->>'hazard_type' = '{hazard}'
  GROUP BY case_key, candidate_id
),
answers AS (
  SELECT DISTINCT ON (case_key, person) case_key, person, verdict
  FROM (
    SELECT case_key, person, verdict, 0 AS rank
    FROM ({_crop_heads_sql(crop_verdicts)}) crop_heads
    UNION ALL
    SELECT c.case_key, v.key, v.value, 1
    FROM corrections c, jsonb_each_text(coalesce(c.data->'crop_verdicts', '{{}}')) v
    UNION ALL
    SELECT r.case_key, v.key, v.value, 2
    FROM reviews r, jsonb_each_text(coalesce(r.data->'crop_verdicts', '{{}}')) v
    WHERE {human_review}
  ) x
  ORDER BY case_key, person, rank
),
struck AS (
  SELECT c.case_key, e AS person
  FROM corrections c, jsonb_array_elements_text(coalesce(c.data->'excluded_people', '[]')) e
  UNION
  SELECT case_key, person FROM answers
  WHERE verdict IN ('not_person', 'not_cargo', 'invalid_crop')
),
frame_verdict AS (
  SELECT case_key, coalesce(data->>'corrected_verdict', data->>'audited_verdict') AS verdict
  FROM corrections
  UNION ALL
  SELECT r.case_key, r.data->>'verdict' FROM reviews r WHERE {human_review}
),
human_box AS (
  SELECT DISTINCT case_key FROM reviews
  WHERE data->>'helmet_box_status' IN ('drawn', 'accepted_cv')
),
person_row AS (             -- each person's boxes, from their best-boxed judge row
  SELECT DISTINCT ON (case_key, candidate_id) case_key, candidate_id AS person,
         data->'person_box' AS person_box, data->'helmet_box' AS helmet_box,
         (data->>'helmet_box_confidence')::float AS helmet_conf,
         (data->>'image_width')::int AS width, (data->>'image_height')::int AS height
  FROM audit_rows WHERE data->>'hazard_type' = '{hazard}'
  ORDER BY case_key, candidate_id,
           (data->>'helmet_box_confidence')::float DESC NULLS LAST, judged_at DESC
),
box_override AS (           -- a helmet box corrected for one person on review
  SELECT r.case_key, o.key AS person, o.value->'helmet_box' AS box,
         o.value->>'helmet_box_source' AS source,
         (o.value->>'helmet_box_confidence')::float AS conf
  FROM reviews r, jsonb_each(coalesce(r.data->'helmet_box_overrides', '{{}}')) o
),
drawn_box AS (              -- a helmet box a person drew or accepted: [x1, y1, x2, y2]
  SELECT DISTINCT ON (case_key) case_key, data->'helmet_box' AS box
  FROM reviews
  WHERE data->>'helmet_box_status' IN ('drawn', 'accepted_cv')
    AND jsonb_typeof(data->'helmet_box') = 'array'
  ORDER BY case_key, data->>'reviewed_at' DESC NULLS LAST
),
judged AS (
  SELECT f.case_key, f.image_key,
         max(pr.width) AS width, max(pr.height) AS height,
         -- every kept person's boxes, for labels: `wearing` is a helmet
         -- answer, `auto` the best non-hand-drawn helmet box for them
         jsonb_agg(jsonb_build_object(
           'candidate_id', p.person, 'verdict', an.verdict,
           'person_box', pr.person_box,
           'wearing', {wearing},
           'auto', CASE WHEN bo.box IS NOT NULL
                         AND (coalesce(bo.source, 'cv') <> 'cv' OR bo.conf >= 0.5) THEN bo.box
                        WHEN pr.helmet_conf >= 0.5 THEN pr.helmet_box END)) AS people,
         count(*) AS kept_people,
         count(*) FILTER (WHERE coalesce(an.verdict, 'no_violation') = 'no_violation') AS wearing,
         count(*) FILTER (WHERE coalesce(an.verdict, 'no_violation') = 'no_violation'
                            AND db.confidence >= 0.5) AS wearing_boxed,
         count(*) FILTER (WHERE an.verdict IN ('violation', 'no_violation')) AS answered,
         count(*) FILTER (WHERE an.verdict = 'violation') AS violations,
         count(*) FILTER (WHERE an.verdict = 'cannot_determine') AS undecided
  FROM frames f
  CROSS JOIN LATERAL unnest(f.people) AS p(person)
  LEFT JOIN answers an ON an.case_key = f.case_key AND an.person = p.person
  LEFT JOIN detector_box db ON db.case_key = f.case_key AND db.person = p.person
  LEFT JOIN person_row pr ON pr.case_key = f.case_key AND pr.person = p.person
  LEFT JOIN box_override bo ON bo.case_key = f.case_key AND bo.person = p.person
  WHERE NOT EXISTS (SELECT 1 FROM struck s WHERE s.case_key = f.case_key AND s.person = p.person)
  GROUP BY f.case_key, f.image_key
)
SELECT 's3://{REVIEW_IMAGE_BUCKET}/' || j.image_key AS image,
       '{hazard}' AS hazard_type,
       j.case_key, j.kept_people, j.violations,
       {box} AS helmet_box,
       j.width, j.height, j.people, dbx.box AS drawn_box
FROM judged j
LEFT JOIN human_box hb ON hb.case_key = j.case_key
LEFT JOIN drawn_box dbx ON dbx.case_key = j.case_key
WHERE j.kept_people > 0
  AND (j.answered = j.kept_people
   OR (j.undecided = 0 AND EXISTS (
         SELECT 1 FROM frame_verdict fv
         WHERE fv.case_key = j.case_key
           AND ((fv.verdict = 'no_violation' AND j.violations = 0)
                OR (fv.verdict = 'violation' AND j.kept_people = 1)))))
) t
{keep}
ORDER BY helmet_box, case_key"""


# --- where frames drop out before retraining (2026-11-05) --------------------
#
# Every judged frame, followed from receipt to "ready for retraining" or to
# the step where it stops, for the Readiness flow card. The same human-only
# rule as `preset_sql` -- the answers, struck-out people and frame verdicts
# below are its CTEs, unchanged -- so "Fully resolved" here is exactly the
# frames the class drop-down lists, and the two box nodes are exactly its
# "ready" / "test" scopes. A frame belongs to ONE class (checked
# 2026-11-05: no case_key has two hazard types), so the classes add up.
#
# Which human step a frame is filed under, first match wins:
#   Crop Similarity  corrections.similarity_human_crop_ids / provenance, or
#                    a review with review_origin = human_crop_pool
#   Audit page       a corrections row: decision_origin human_assisted is
#                    "with suggestion", anything else "independent"
#   Escalations      a human review with a verdict or crop verdicts, or a
#                    human crop verdict in the escalation lane
#   (Audit page)     a human crop verdict in the audit lane
#   Box only         a review that fixed the helmet box and gave no verdict
#   nobody           Pending escalation / Not audited (VLM only)
#
# A frame the detector skipped ("no person") stops there -- unless a person
# audited it anyway and answered its people, as `preset_sql` counts it.
# Those carry on from "No person / skipped" to their human step, so the
# two agree frame for frame.

READINESS_STEPS = {
    # name -> role: flow | human | fix | ready | out. The page colours by it.
    "Frames received": "flow", "Inference found people": "flow",
    "No person / skipped": "out", "Escalated by VLM": "flow", "Settled by VLM": "flow",
    "Answered in Crop Similarity": "human", "Audited (independent)": "human",
    "Audited (with suggestion)": "human", "Reviewed on Escalations": "human",
    "Box fixed, verdict still VLM": "fix", "Pending escalation": "fix",
    "Not audited (VLM only)": "fix", "Fully resolved": "human",
    "Violation, but who? (multi-person)": "fix", "Person unanswered": "fix",
    "Cannot determine": "fix", "All people struck out": "out",
    "Box: human": "ready", "Box: detector >= 0.5": "ready", "Box missing": "fix",
}
_HUMAN_STEPS = ("Answered in Crop Similarity", "Audited (independent)",
                "Audited (with suggestion)", "Reviewed on Escalations")


def readiness_sql(*, crop_verdicts: bool = True) -> str:
    """One row per (class, path through the steps), with a frame count."""
    human_review = ("coalesce(r.data->>'review_origin', 'human') <> 'similarity_prefill' "
                    "AND coalesce(r.data->>'auto_settled', 'false') <> 'true'")
    no_person = ("(a.data->>'outcome' = 'SKIP' OR a.data->>'reason_code' IN "
                 "('no_person_detected', 'no_person_present'))")
    human = ", ".join(f"'{s}'" for s in _HUMAN_STEPS)
    return f"""WITH frames AS (
  SELECT a.case_key, min(a.data->>'hazard_type') AS hazard,
         bool_or(a.data->>'outcome' IN ('ESCALATE', 'AUDIT_REQUIRED')) AS escalated,
         bool_and({no_person}) AS skipped,
         array_agg(DISTINCT a.candidate_id) AS people     -- as preset_sql, exactly
  FROM audit_rows a WHERE a.data->>'hazard_type' IS NOT NULL
  GROUP BY a.case_key
),
detector_box AS (
  SELECT case_key, candidate_id AS person, max((data->>'helmet_box_confidence')::float) AS confidence
  FROM audit_rows GROUP BY case_key, candidate_id
),
head AS (
  {_crop_heads_sql(crop_verdicts)}
),
answers AS (
  SELECT DISTINCT ON (case_key, person) case_key, person, verdict
  FROM (
    SELECT case_key, person, verdict, 0 AS rank FROM head
    UNION ALL
    SELECT c.case_key, v.key, v.value, 1
    FROM corrections c, jsonb_each_text(coalesce(c.data->'crop_verdicts', '{{}}')) v
    UNION ALL
    SELECT r.case_key, v.key, v.value, 2
    FROM reviews r, jsonb_each_text(coalesce(r.data->'crop_verdicts', '{{}}')) v
    WHERE {human_review}
  ) x
  ORDER BY case_key, person, rank
),
struck AS (
  SELECT c.case_key, e AS person
  FROM corrections c, jsonb_array_elements_text(coalesce(c.data->'excluded_people', '[]')) e
  UNION
  SELECT case_key, person FROM answers WHERE verdict IN ('not_person', 'not_cargo', 'invalid_crop')
),
frame_verdict AS (
  SELECT case_key, coalesce(data->>'corrected_verdict', data->>'audited_verdict') AS verdict
  FROM corrections
  UNION ALL
  SELECT r.case_key, r.data->>'verdict' FROM reviews r WHERE {human_review}
),
human_box AS (
  SELECT DISTINCT case_key FROM reviews WHERE data->>'helmet_box_status' IN ('drawn', 'accepted_cv')
),
audit AS (
  SELECT case_key,
         bool_or(jsonb_array_length(coalesce(data->'similarity_human_crop_ids', '[]')) > 0
                 OR data ? 'similarity_decision_provenance') AS similarity,
         bool_or(data->>'decision_origin' = 'human_assisted') AS assisted
  FROM corrections GROUP BY case_key
),
review AS (
  SELECT r.case_key,
         bool_or(r.data->>'review_origin' = 'human_crop_pool') AS similarity,
         bool_or({human_review} AND (r.data ? 'verdict' OR r.data ? 'crop_verdicts')) AS answered,
         bool_or(r.data ? 'helmet_box_status' OR r.data ? 'helmet_box') AS boxed
  FROM reviews r GROUP BY r.case_key
),
lanes AS (
  SELECT case_key, bool_or(lane = 'escalation') AS escalation FROM head GROUP BY case_key
),
judged AS (
  SELECT f.case_key,
         count(*) AS kept_people,
         count(*) FILTER (WHERE coalesce(an.verdict, 'no_violation') = 'no_violation') AS wearing,
         count(*) FILTER (WHERE coalesce(an.verdict, 'no_violation') = 'no_violation'
                            AND db.confidence >= 0.5) AS wearing_boxed,
         count(*) FILTER (WHERE an.verdict IN ('violation', 'no_violation')) AS answered,
         count(*) FILTER (WHERE an.verdict = 'violation') AS violations,
         count(*) FILTER (WHERE an.verdict = 'cannot_determine') AS undecided
  FROM frames f
  CROSS JOIN LATERAL unnest(f.people) AS p(person)
  LEFT JOIN answers an ON an.case_key = f.case_key AND an.person = p.person
  LEFT JOIN detector_box db ON db.case_key = f.case_key AND db.person = p.person
  WHERE NOT EXISTS (SELECT 1 FROM struck s WHERE s.case_key = f.case_key AND s.person = p.person)
  GROUP BY f.case_key
),
stepped AS (
  SELECT f.case_key, f.hazard, f.skipped, f.escalated,
         CASE WHEN au.similarity OR rv.similarity THEN 'Answered in Crop Similarity'
              WHEN au.case_key IS NOT NULL AND au.assisted THEN 'Audited (with suggestion)'
              WHEN au.case_key IS NOT NULL THEN 'Audited (independent)'
              WHEN rv.answered OR ln.escalation THEN 'Reviewed on Escalations'
              WHEN ln.case_key IS NOT NULL THEN 'Audited (independent)'
              WHEN rv.boxed THEN 'Box fixed, verdict still VLM'
              WHEN f.escalated THEN 'Pending escalation'
              ELSE 'Not audited (VLM only)' END AS human_step,
         coalesce(j.kept_people, 0) AS kept, j.answered, j.violations, j.undecided,
         j.wearing, j.wearing_boxed, hb.case_key IS NOT NULL AS human_boxed
  FROM frames f
  LEFT JOIN audit au ON au.case_key = f.case_key
  LEFT JOIN review rv ON rv.case_key = f.case_key
  LEFT JOIN lanes ln ON ln.case_key = f.case_key
  LEFT JOIN judged j ON j.case_key = f.case_key
  LEFT JOIN human_box hb ON hb.case_key = f.case_key
),
resolved AS (
  SELECT s.*,
         CASE WHEN s.human_step NOT IN ({human}) THEN NULL
              WHEN s.kept = 0 THEN 'All people struck out'
              WHEN s.answered = s.kept
                OR (s.undecided = 0 AND EXISTS (
                      SELECT 1 FROM frame_verdict fv WHERE fv.case_key = s.case_key
                        AND ((fv.verdict = 'no_violation' AND s.violations = 0)
                             OR (fv.verdict = 'violation' AND s.kept = 1)))) THEN 'Fully resolved'
              WHEN s.undecided > 0 THEN 'Cannot determine'
              WHEN s.kept > 1 AND EXISTS (SELECT 1 FROM frame_verdict fv WHERE fv.case_key = s.case_key
                                            AND fv.verdict = 'violation')
                THEN 'Violation, but who? (multi-person)'
              ELSE 'Person unanswered' END AS outcome
  FROM stepped s
)
SELECT hazard,
       CASE WHEN skipped THEN 'No person / skipped' ELSE 'Inference found people' END AS found,
       CASE WHEN skipped THEN NULL WHEN escalated THEN 'Escalated by VLM' ELSE 'Settled by VLM' END AS vlm,
       CASE WHEN skipped AND outcome IS NULL THEN NULL ELSE human_step END AS human_step,
       outcome,
       CASE WHEN outcome IS DISTINCT FROM 'Fully resolved' OR hazard <> '{BOX_CLASS}' THEN NULL
            WHEN human_boxed AND wearing <= 1 THEN 'Box: human'
            WHEN wearing_boxed = wearing THEN 'Box: detector >= 0.5'
            ELSE 'Box missing' END AS box,
       count(*) AS frames
FROM resolved
GROUP BY 1, 2, 3, 4, 5, 6
ORDER BY 1, 7 DESC"""


READINESS_CACHE_SECONDS = 60
_readiness_cache = {}
_readiness_locks = {key: threading.Lock() for key in DATABASES}


def readiness(key: str) -> dict:
    """Reuse successful statistics for 60 seconds; coalesce concurrent readers."""
    _database(key)
    with _readiness_locks[key]:
        cached = _readiness_cache.get(key)
        if cached and time.monotonic() - cached[0] < READINESS_CACHE_SECONDS:
            return copy.deepcopy(cached[1])
        result = _readiness_uncached(key)
        _readiness_cache[key] = (time.monotonic(), result)
        return copy.deepcopy(result)


def _readiness_uncached(key: str) -> dict:
    """The flow for every class and for all of them together:
    `{measured_at, steps, frames: {class: n}, links: {class: [{source, target, value}]}}`.
    Read live; nothing is cached, so the numbers are as of the request."""
    out = _invoke(key, {"action": "query", "sql": readiness_sql(crop_verdicts=has_crop_verdicts(key))})
    links: dict[str, dict[tuple, int]] = {"all": {}}
    frames: dict[str, int] = {"all": 0}
    for hazard, *steps, count in out["rows"]:
        hazard, count = str(hazard), int(count or 0)
        path = ["Frames received"] + [s for s in steps if s]
        frames[hazard] = frames.get(hazard, 0) + count
        frames["all"] += count
        for name in (hazard, "all"):
            bucket = links.setdefault(name, {})
            for source, target in zip(path, path[1:]):
                bucket[(source, target)] = bucket.get((source, target), 0) + count
    return {
        "measured_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "steps": READINESS_STEPS,
        "box_class": BOX_CLASS,
        "frames": frames,
        "links": {name: [{"source": s, "target": t, "value": v}
                         for (s, t), v in sorted(pairs.items(), key=lambda kv: -kv[1])]
                  for name, pairs in links.items()},
    }


# --- pulling the images a query names into a training folder (2026-10-29) ---

#: Most images one pull copies. Each is a server-side S3 copy, done in
#: parallel inside the request; past this a pull would outlast it.
PULL_LIMIT = 5000
#: Copies in flight at once.
PULL_WORKERS = 16
#: Never written into: the code and weights the pipelines run from.
PROTECTED = ("custom", "codebuild-source", "track2-app-source", "track2-yolo-weights")


def label_key_for(image_key: str) -> str:
    """Where Ultralytics would look for this image's label: `/images/`
    swapped for `/labels/`, extension for `.txt`. "" when the image is
    not under an `images/` folder, so has no label by that rule."""
    return storage.label_path_for(image_key)


def split_for(uri: str, train_percent: int) -> str:
    """"train" or "val", fixed per image: the same image lands on the same
    side every time a pull is repeated, so re-pulling cannot move an
    image from val into train."""
    if train_percent >= 100:
        return "train"
    if train_percent <= 0:
        return "val"
    bucket_of = int(hashlib.sha1(uri.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket_of < train_percent else "val"


def _exists(bucket: str, key: str) -> bool:
    try:
        storage.s3.head_object(Bucket=bucket, Key=key)
        return True
    except Exception:                                               # noqa: BLE001
        return False


def copy_plan(images: list[dict], train_percent: int) -> list:
    """Shared naming/split plan for manual pulls and scheduled discovery."""
    plan, taken = [], set()
    for image in images:
        name = image["key"].rsplit("/", 1)[-1]
        if "." not in name:
            parent = image["key"].rsplit("/", 2)[-2] if image["key"].count("/") else name
            name = f"{parent}.jpg"
        if name in taken:
            stem, _, ext = name.rpartition(".")
            name = f"{stem}_{hashlib.sha1(image['uri'].encode()).hexdigest()[:8]}.{ext}"
        taken.add(name)
        plan.append((image, split_for(image["uri"], train_percent), name))
    return plan


def _copy_with_capture(source_bucket, source_key, dest_bucket, dest_key, captured_at):
    """Preserve source metadata while attaching the SQL capture clock."""
    head = storage.s3.head_object(Bucket=source_bucket, Key=source_key)
    options = {key: head[key] for key in (
        "ContentType", "CacheControl", "ContentDisposition", "ContentEncoding",
        "ContentLanguage", "Expires") if key in head}
    metadata = {k: v for k, v in head.get("Metadata", {}).items()
                if k not in ("captured_at", "capture_date_status")}
    metadata.update(capture_metadata(captured_at))
    options.update(MetadataDirective="REPLACE", Metadata=metadata)
    storage.s3.copy_object(Bucket=dest_bucket, Key=dest_key,
                          CopySource={"Bucket": source_bucket, "Key": source_key}, **options)


def capture_metadata(captured_at):
    # An undated SQL frame must not silently become a new frame on upload.
    return {"captured_at": captured_at} if captured_at else {"capture_date_status": "missing"}


def _stamp_existing_capture(bucket, key, captured_at):
    head = storage.s3.head_object(Bucket=bucket, Key=key)
    if any(head.get("Metadata", {}).get(k) != v for k, v in capture_metadata(captured_at).items()):
        _copy_with_capture(bucket, key, bucket, key, captured_at)


#: Columns read as a frame's capture moment, in order. A query that names
#: one of these outright wins over the stamp inside `case_key`.
CAPTURE_COLUMNS = ("captured_at", "capture_time", "capture_at")


def capture_moment(row: dict, image_key: str = "") -> _dt.datetime | None:
    """When a frame was captured, or None when nothing says.

    The review database has no capture column. The moment is the
    `20260602T014129Z` stamp inside `case_key` (checked 2026-11-13: 7,006 of
    the 7,020 `no_helmet` frames carry one). `data->>'timestamp'` and
    `judged_at` are when the frame was REVIEWED -- months later -- and are
    deliberately not read: filing by them would make every frame look as
    new as its review and flatten the decay curve.

    None is a fact, not a gap to fill: the caller counts it and leaves the
    frame out of the weeks rather than inventing a date.
    """
    from .. import pull_control as pc
    for column in CAPTURE_COLUMNS:
        value = row.get(column)
        if not value:
            continue
        try:
            moment = _dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            continue
        return moment if moment.tzinfo else moment.replace(tzinfo=_dt.timezone.utc)
    for text in (row.get("case_key"), image_key):
        if text:
            moment = pc.capture_time(str(text))
            if moment is not None:
                return moment
    return None


def week_plan(images: list[dict], train_percent: int, *, by_week: bool = False,
              config: dict | None = None, weeks: list | None = None) -> dict:
    """Where each image goes: `copy_plan` plus the week folder it is filed in.

    `entries` are `(image, side, name, week)`; `week` is "" when not filing
    by week. The week is Pull Control's own arithmetic (`project_week` over
    its cut-off and week length), so a SQL frame and a Pull Control file
    captured the same day land in the same `week_N`, and Retention ages them
    together. Frames with no capture moment, or that fall in no week the
    configuration allows, are counted and left out -- never filed into the
    current week, which would make old frames look new.

    Pure apart from reading the config and week rows: nothing is created.
    `new_weeks` are the week rows the caller must create before copying.
    """
    plan = copy_plan(images, train_percent)
    if not by_week:
        return {"entries": [(i, s, n, "") for i, s, n in plan],
                "undated": 0, "no_week": 0, "new_weeks": []}
    from .. import pull_control as pc
    config = config if config is not None else pc.read_config()
    known = list(weeks if weeks is not None else pc.list_weeks())
    entries, new_weeks, undated, no_week = [], [], 0, 0
    for image, side, name in plan:
        text = image.get("captured_at") or ""
        if not text:
            undated += 1
            continue
        week, projected = pc.project_week(_dt.datetime.fromisoformat(text), known, config)
        if not week:
            no_week += 1
            continue
        for row in projected:
            new_weeks.append(row)
            known.append(row)
        entries.append((image, side, name, week["name"]))
    return {"entries": entries, "undated": undated, "no_week": no_week,
            "new_weeks": new_weeks}


def week_destination(config: dict | None = None) -> tuple[str, str]:
    """`(bucket, root)` that week folders live in: Pull Control's root.

    One root for every source of weeks, so Retention, the yaml builder and
    the chain see SQL frames with no change of their own.
    """
    from .. import pull_control as pc
    config = config if config is not None else pc.read_config()
    root = str(config.get("root") or "").strip().strip("/")
    if not root:
        raise ValueError("Pull Control has no root folder set, so there are no weeks "
                         "to file into. Set its root first.")
    return pc.destination_bucket(config), root


def target_keys(dest_folder: str, side: str, name: str, week: str = "") -> tuple[str, str]:
    """`(image_key, label_key)` for one entry of `week_plan`."""
    base = f"{dest_folder}/{week}" if week else dest_folder
    return (f"{base}/images/{side}/{name}",
            f"{base}/labels/{side}/{name.rsplit('.', 1)[0]}.txt")


def _count_weeks(done: list) -> dict:
    out: dict = {}
    for d in done:
        if d.get("week"):
            out[d["week"]] = out.get(d["week"], 0) + 1
    return dict(sorted(out.items(), key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0)))


_pull_lock = threading.Lock()


def serialized_pull(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        with _pull_lock:
            return fn(*args, **kwargs)
    return wrapped


@serialized_pull
def pull(key: str, sql: str, *, bucket: str = "", folder: str = "",
         dest_bucket: str, dest_folder: str, train_percent: int = 100,
         with_labels: bool = True, progress=None, class_ids=None, query_result=None,
         by_week: bool = False) -> dict:
    """Run the query, then copy every image it names into
    `dest_bucket/dest_folder` in the layout a training run reads:

        <dest>/images/train/<name>   <dest>/labels/train/<stem>.txt
        <dest>/images/val/<name>     <dest>/labels/val/<stem>.txt

    With `with_labels`, each image gets a label: written from the boxes in
    the database when the query returned them (see `frame_labels`; frames
    without any available boxes are left out, and counted), otherwise copied
    from where Ultralytics would look beside the source image. A data.yaml
    naming the classes is written when labels were generated. Without it,
    images only.

    Nothing is overwritten or deleted: a name already at the destination
    is skipped, so a pull can be repeated after the query finds more.
    `sources.json` maps each copied file back to where it came from, and
    `query.json` records the query that chose them -- the only record of
    why these images are in this folder.

    With `by_week`, the destination is Pull Control's root instead of
    `dest_bucket/dest_folder`, and each frame is filed by its capture date:

        <root>/week_N/images/{train,val}/<name>   (+ labels/ beside it)

    which is the layout Retention's inventory and the yaml builder read.
    """
    config = None
    if by_week:
        from .. import pull_control as pc
        config = pc.read_config()
        dest_bucket, dest_folder = week_destination(config)
    dest_bucket = (dest_bucket or "").strip()
    dest_folder = (dest_folder or "").strip().strip("/")
    if not dest_bucket or not dest_folder:
        raise ValueError("Choose a bucket and a folder to pull the images into.")
    if any(dest_folder == p or dest_folder.startswith(p + "/") for p in PROTECTED):
        raise ValueError(f"{dest_folder} holds code or weights the pipelines run from; "
                         "pull into another folder.")
    train_percent = max(0, min(100, int(train_percent)))

    if progress:
        progress({"phase": "querying", "completed": 0, "total": 0})
    result = query_result if query_result is not None else run(key, sql, bucket=bucket, folder=folder)
    images = [i for i in result["images"] if i.get("bucket")]
    bare = len(result["images"]) - len(images)
    if not images:
        raise ValueError("The query names no images with a bucket to copy from"
                         + (f" ({bare} bare paths: choose the bucket they are in)" if bare else "")
                         + ".")
    if len(images) > PULL_LIMIT:
        raise ValueError(f"The query names {len(images):,} images; one pull copies at most "
                         f"{PULL_LIMIT:,}. Add a LIMIT, or pull in parts.")

    # One file name per image. Two sources sharing a name would otherwise
    # overwrite each other's label, so the second gets a short tag.
    incomplete = 0
    if with_labels:
        kept = []
        for image in images:
            if image.get("labels") and not image["labels"].get("boxes"):
                incomplete += 1
                continue
            kept.append(image)
        images = kept
    generated = with_labels and any(i.get("labels") for i in images)
    yaml_body = data_yaml_text()
    if generated and class_ids is not None:
        import yaml
        from .sql_training_export import exists
        available = {entry["name"] for entry in label_catalog(images)}
        if (not class_ids or not available.issubset(class_ids)
                or any(type(v) is not int or not 0 <= v <= 99 for v in class_ids.values())
                or len(set(class_ids.values())) != len(class_ids)):
            raise ValueError("Every available label needs a different whole-number class ID from 0 to 99.")
        yaml_key = f"{dest_folder}/data.yaml"
        if exists(dest_bucket, yaml_key):
            yaml_body = storage.s3.get_object(Bucket=dest_bucket, Key=yaml_key)["Body"].read().decode()
            names = yaml.safe_load(yaml_body).get("names", {})
            names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
            if any(names.get(cid) != name for name, cid in class_ids.items()):
                raise ValueError("This folder uses different class IDs. Choose a new folder for the changed mapping.")
        else:
            if by_week:
                # Labels sit inside the week folders, not under the root.
                listed = storage.s3.list_objects_v2(Bucket=dest_bucket, Prefix=dest_folder + "/", MaxKeys=1000)
                existing = {"Contents": [o for o in listed.get("Contents", []) if "/labels/" in o["Key"]]}
            else:
                existing = storage.s3.list_objects_v2(Bucket=dest_bucket, Prefix=dest_folder + "/labels/", MaxKeys=1)
            if existing.get("Contents"):
                raise ValueError("Existing labels have no data.yaml to verify their class IDs. Choose a new folder.")
            names = {i: f"unused_{i}" for i in range(max(class_ids.values()) + 1)}
            names.update({cid: name for name, cid in class_ids.items()})
            yaml_body = yaml.safe_dump({"path": ".", "train": "images/train", "val": "images/val", "names": names}, sort_keys=False)
        for image in images:
            if image.get("labels"):
                image["labels"] = {**image["labels"], "boxes": [
                    {**b, "cls": class_ids[b["name"]]} for b in image["labels"]["boxes"]]}

    placed = week_plan(images, train_percent, by_week=by_week, config=config)
    plan = placed["entries"]
    if by_week:
        from .. import pull_control as pc
        for row in placed["new_weeks"]:
            # A week row, so Pull Control's week list shows what was filed.
            pc.create_week(name=row["name"], starts_at=row["starts_at"])

    def copy(entry):
        image, side, name, week = entry
        moment = capture_moment({"captured_at": image.get("captured_at")}, image["key"])
        captured_at = moment.astimezone(_dt.timezone.utc).isoformat() if moment else ""
        target, label_target = target_keys(dest_folder, side, name, week)
        out = {"image": image["uri"], "target": target, "side": side, "week": week,
               "copied": False, "label": "", "error": ""}
        try:
            if _exists(dest_bucket, target):
                _stamp_existing_capture(dest_bucket, target, captured_at)
                out["skipped"] = True
            else:
                _copy_with_capture(image["bucket"], image["key"], dest_bucket, target, captured_at)
                out["copied"] = True
            if not with_labels:
                return out
            if image.get("labels"):
                if not _exists(dest_bucket, label_target):
                    storage.s3.put_object(Bucket=dest_bucket, Key=label_target,
                                          Body=yolo_text(image["labels"]).encode(),
                                          ContentType="text/plain",
                                          Metadata=capture_metadata(captured_at))
                else:
                    _stamp_existing_capture(dest_bucket, label_target, captured_at)
                out["label"] = "database"
                return out
            source_label = label_key_for(image["key"])
            if source_label and _exists(image["bucket"], source_label):
                if not _exists(dest_bucket, label_target):
                    _copy_with_capture(image["bucket"], source_label, dest_bucket, label_target, captured_at)
                else:
                    _stamp_existing_capture(dest_bucket, label_target, captured_at)
                out["label"] = f"s3://{image['bucket']}/{source_label}"
        except Exception as exc:                                    # noqa: BLE001
            out["error"] = str(exc)
        return out

    counters = {"phase": "copying", "completed": 0, "total": len(plan),
                "copied": 0, "skipped": 0, "failed": 0, "left_out_incomplete": incomplete}
    if progress:
        progress(dict(counters))
    with ThreadPoolExecutor(max_workers=PULL_WORKERS) as pool:
        futures = {pool.submit(copy, entry): i for i, entry in enumerate(plan)}
        done = [None] * len(plan)
        for future in as_completed(futures):
            item = future.result()
            done[futures[future]] = item
            counters["completed"] += 1
            counters["failed"] += bool(item["error"])
            counters["copied"] += bool(item["copied"] and not item["error"])
            counters["skipped"] += bool(item.get("skipped") and not item["error"])
            if progress:
                progress(dict(counters))
    if progress:
        progress({**counters, "phase": "finalizing"})

    ok = [d for d in done if not d["error"]]
    sources_key = f"{dest_folder}/sources.json"
    try:
        sources = json.loads(storage.s3.get_object(
            Bucket=dest_bucket, Key=sources_key)["Body"].read())
    except Exception:                                               # noqa: BLE001
        sources = {}
    for d in ok:
        sources[d["target"]] = d["image"]
        if d["label"] and d["label"] != "database":
            sources[d["target"].replace("/images/", "/labels/", 1).rsplit(".", 1)[0]
                    + ".txt"] = d["label"]
    summary = {
        "bucket": dest_bucket, "folder": dest_folder,
        "found": len(images), "copied": sum(d["copied"] for d in ok),
        "skipped": sum(bool(d.get("skipped")) for d in ok),
        "with_label": sum(bool(d["label"]) for d in ok),
        "train": sum(d["side"] == "train" for d in ok),
        "val": sum(d["side"] == "val" for d in ok),
        "bare_paths_left_out": bare,
        "left_out_incomplete": incomplete,
        "by_week": by_week,
        "left_out_undated": placed["undated"],
        "left_out_no_week": placed["no_week"],
        "weeks": _count_weeks(ok),
        "labels_from": "database" if generated else ("source" if with_labels else "none"),
        "failed": len(done) - len(ok),
        "errors": [f"{d['image']}: {d['error']}" for d in done if d["error"]][:10],
    }
    storage.s3.put_object(Bucket=dest_bucket, Key=sources_key,
                          Body=json.dumps(sources, indent=1).encode(),
                          ContentType="application/json")
    if generated:
        storage.s3.put_object(Bucket=dest_bucket, Key=f"{dest_folder}/data.yaml",
                              Body=yaml_body.encode(), ContentType="text/yaml")
    storage.s3.put_object(
        Bucket=dest_bucket, Key=f"{dest_folder}/query.json",
        Body=json.dumps({"database": key, "sql": sql, "bucket": bucket, "folder": folder,
                         "train_percent": train_percent, "with_labels": with_labels,
                         "class_ids": class_ids, "by_week": by_week,
                         "at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                         "summary": summary}, indent=1).encode(),
        ContentType="application/json")
    return summary
