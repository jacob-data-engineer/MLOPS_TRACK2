"""Inventory tracked source without importing application code or running jobs."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/user-guide'
OUT.mkdir(parents=True, exist_ok=True)
tracked = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
records = []
for name in tracked:
    path = ROOT / name
    if path.suffix.lower() not in {'.py', '.tsx', '.ts', '.sql', '.tf', '.ps1', '.sh', '.yml', '.yaml', '.toml'} or not path.is_file():
        continue
    text = path.read_text(encoding='utf-8-sig', errors='replace')
    row = {'path': name, 'lines': len(text.splitlines()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    if path.suffix == '.py':
        try:
            tree = ast.parse(text)
            row['definitions'] = [{'name': n.name, 'line': n.lineno} for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        except SyntaxError as exc:
            row['parse_note'] = str(exc)
    if path.suffix in {'.tsx', '.ts'}:
        row['headings'] = sorted(set(re.findall(r'title="([^"\n]+)"', text)))
    records.append(row)
summary = {'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
           'date': '2026-11-30', 'scope': 'Inventory of all tracked code and configuration; targeted behavioral review of reachable Track2 workflows. Not a line-by-line audit or live end-to-end test.',
           'files': len(records), 'lines': sum(r['lines'] for r in records), 'records': records}
(OUT / 'source_inventory.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(f"Inventoried {summary['files']} tracked source/configuration files and {summary['lines']} lines at {summary['source_commit'][:7]}")
