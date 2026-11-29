"""Remap pg_restore SQL identifiers, leaving COPY payloads byte-for-byte intact."""
import re
import sys


def remap(lines):
    copying = False
    for line in lines:
        if copying:
            yield line
            if line.rstrip(b'\r\n') == b'\\.':
                copying = False
            continue
        line = re.sub(rb'(?<![a-zA-Z0-9_])track2_dev\.', b'track2_prod.', line)
        line = line.replace(b'"track2_dev".', b'"track2_prod".')
        line = line.replace(b'CREATE SCHEMA track2_dev;', b'CREATE SCHEMA track2_prod;')
        line = line.replace(b'COMMENT ON SCHEMA track2_dev ', b'COMMENT ON SCHEMA track2_prod ')
        copying = line.startswith(b'COPY ') and b' FROM stdin;' in line
        yield line
    if copying:
        raise ValueError('Truncated COPY payload')


if __name__ == '__main__':
    sys.stdout.buffer.writelines(remap(sys.stdin.buffer))
