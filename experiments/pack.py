"""Bundle the finished runs and verify counts, conditions, replays and hashes."""
import csv
import hashlib
import json
import os
import runpy
import re
from pathlib import Path
import zipfile

os.umask(0o077)
exp = Path(__file__).resolve().parent
root = exp.parent
archive = exp/'SC2-JEV-1001-1005.zip'

def table(file):
    with (exp/'analysis'/file).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

games = table('games.csv')
audits = table('audit.csv')
assert [int(g['seed']) for g in games]==[1,*range(1000,1006)]
assert len(games)==len(audits)
assert len(table('plans.csv'))==sum(int(g['plans_accepted']) for g in games)
assert len(table('decisions.csv'))==sum(int(g['qwen_requests'])+int(g['astra_requests']) for g in games)
for g,a in zip(games,audits):
    folder=exp/g['stage']/('seed_'+g['seed'])
    assert g['seed']==a['seed'] and a['log_issues']=='0'
    assert all(a[k]=='True' for k in ('settings_ok','replay_match','qwen_events_match','astra_events_match'))
    assert g['event_sha256']==sha256(folder/'events.jsonl')
    assert g['replay_sha256']==sha256(folder/'game.SC2Replay')
    assert g['map']=='GresvanAIE' and g['planner_model']=='gpt-6-astra' and g['model']=='qwen3:8b'
    assert g['result'] in ('Victory','Defeat','Tie')

secret = runpy.run_path(str(root/'astra_local.py'))['ASTRA_API_KEY'].encode()
source = root/'Jev_Star/macro'
files = [exp/name for name in ('README.md','play.py','collect.py','audit.py')]
for sub in ('analysis','smoke','pilot','series','attempts'):
    files.extend(f for f in sorted((exp/sub).rglob('*')) if f.is_file() and not f.is_symlink()
                 and f.suffix in ('.md','.log','.json','.jsonl','.csv','.html','.SC2Replay'))
pilot = exp/'pilot/seed_1000/source-fingerprints.json'
manifest = json.loads(pilot.read_text())
for file in (exp/'series').glob('seed_*/source-fingerprints.json'):
    assert json.loads(file.read_text())==manifest, file
for name,digest in manifest.items():
    path = source/name
    if path.suffix=='.py' and path.resolve().is_relative_to(source) and sha256(path)==digest:
        files.append(path)
files.extend([root/'qwen/SHA256SUMS',root/'checks/engine-signals.log'])
temp = archive.with_suffix('.zip.part')
with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as out:
    for f in files:
        data=f.read_bytes()
        if secret in data or b'Authorization: Bearer' in data or re.search(rb'tq_[a-z0-9]{16}_[A-Za-z0-9_-]{24,}',data):
            raise ValueError(f'Unexpected credential in {f}')
        out.writestr(f.relative_to(root).as_posix(),data)
with zipfile.ZipFile(temp) as z:
    assert z.testzip() is None
    print('members',len(z.namelist()),'size',temp.stat().st_size,flush=True)
temp.replace(archive)
print(sha256(archive),flush=True)
