"""ZIP policy and bounded, content-based size projections."""
import math
from pathlib import PurePosixPath
import zlib

LEVELS = {'none': 0, 'low': 1, 'medium': 6, 'maximum': 9}


def validate(value):
    if value not in LEVELS:
        raise ValueError('Choose none, low, medium, or maximum ZIP compression.')
    return value


def projections(wanted, keys, sizes, s3, progress=None):
    """Sample at most 24 files, 192 KiB each, with conditional range reads.

    Group by suffix and size band. Extrapolate measured DEFLATE ratios within
    each group. Generated files are budgeted separately without assuming savings.
    Failure to sample any group makes compressed totals unknown, never zero.
    """
    report = progress or (lambda *args: None)
    groups = {}
    for (path, _, _), key in zip(wanted, keys):
        size = sizes[key]
        if size is None:
            return None, 0, 0
        group = (PurePosixPath(path).suffix.lower(), size > 1024 * 1024)
        groups.setdefault(group, []).append((key, size))
    if len(groups) > 12:
        return None, 0, 0
    sample_total = sum(min(2, len(set(members))) for members in groups.values())
    report('Sampling ZIP compression', 0, sample_total)
    totals = {name: 0 for name in LEVELS if name != 'none'}
    sampled_bytes = sampled_files = 0
    try:
        for members in groups.values():
            unique = sorted(set(members), key=lambda item: item[1])
            samples = [unique[0]] if len(unique) == 1 else [unique[0], unique[-1]]
            measured = {name: 0 for name in totals}
            source = 0
            for (uri, stored, expected), size in samples:
                report('Sampling ZIP compression', sampled_files, sample_total)
                if size == 0:
                    sampled_files += 1
                    report('Sampling ZIP compression', sampled_files, sample_total)
                    continue
                target = stored or uri
                bucket, key = target.removeprefix('s3://').split('/', 1)
                head = s3.head_object(Bucket=bucket, Key=key)
                if int(head['ContentLength']) != size:
                    raise ValueError('Source changed during review')
                etag = head['ETag']
                if expected and expected.strip('"') != etag.strip('"'):
                    raise ValueError('Source changed during review')
                ranges = [(0, size - 1)] if size <= 196608 else [
                    (0, 65535), (size // 2, size // 2 + 65535), (size - 65536, size - 1)]
                for start, end in ranges:
                    response = s3.get_object(Bucket=bucket, Key=key,
                                             Range=f'bytes={start}-{end}', IfMatch=etag)
                    body = response['Body']
                    try:
                        data = body.read(end - start + 2)
                    finally:
                        body.close()
                    if len(data) != end - start + 1:
                        raise ValueError('Incomplete compression sample')
                    source += len(data)
                    for name in totals:
                        compressor = zlib.compressobj(LEVELS[name], zlib.DEFLATED, -15)
                        measured[name] += len(compressor.compress(data) + compressor.flush())
                sampled_files += 1
                report('Sampling ZIP compression', sampled_files, sample_total)
            sampled_bytes += source
            total = sum(size for _, size in members)
            for name in totals:
                totals[name] += math.ceil(total * measured[name] / source) if source else 0
    except Exception:
        return None, sampled_files, sampled_bytes
    return totals, sampled_files, sampled_bytes
