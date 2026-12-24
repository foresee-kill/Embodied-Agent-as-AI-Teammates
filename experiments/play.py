"""Run real-time Qwen + Astra experiments."""
import argparse
import csv
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
os.umask(0o077)


def gpu_rows():
    fields = 'index,uuid,name,memory.free,memory.used,utilization.gpu'
    result = subprocess.check_output(['nvidia-smi', '--query-gpu=' + fields,
                                      '--format=csv,noheader,nounits'], text=True, timeout=8)
    return list(csv.reader(result.splitlines(), skipinitialspace=True))


def launch(group, seed, run):
    if run.exists() or run.with_suffix('.console.log').exists():
        raise FileExistsError(run)
    short = group == 'smoke'
    devices = [r for r in gpu_rows() if int(r[3]) >= 16384]
    if not devices:
        raise RuntimeError('No GPU with 16 GiB free')
    gpu = min(devices, key=lambda r: int(r[5]) - int(r[3])/512)
    gpu_index = gpu[0]
    digest = (ROOT / 'qwen/SHA256SUMS').read_text().split()[0]
    fast_copy = Path('/var/snap/ollama/common/models/blobs') / ('sha256-' + digest)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu[1])
    if fast_copy.is_file():
        env['SC2_QWEN_GGUF'] = str(fast_copy)
    cmd = ['./sc2','astra','--map','GresvanAIE','--opponent-race','Zerg',
           '--difficulty','VeryHard','--seed',str(seed),'--game-time-limit',
           '90' if short else '1200','--max-planner-requests','2' if short else '80',
           '--output-dir',str(run)]
    print(dt.datetime.now().isoformat(),group,seed,'GPU',gpu_index,flush=True)
    with run.with_suffix('.console.log').open('x') as log, run.with_suffix('.gpu.csv').open('x') as metrics:
        writer = csv.writer(metrics)
        writer.writerow(['utc','gpu','uuid','name','free_mib','used_mib','utilization_pct'])
        child = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT,env=env)
        while child.poll() is None:
            if gpu:
                writer.writerow([dt.datetime.now(dt.timezone.utc).isoformat(), *gpu])
                metrics.flush()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    gpu = next(r for r in gpu_rows() if r[0] == gpu_index)
                except (StopIteration,subprocess.SubprocessError):
                    gpu = None
    if child.returncode:
        raise RuntimeError(f'Game failed, exit {child.returncode}: {run}')


def validate(run):
    summary = json.loads((run / 'summary.json').read_text())
    stats = summary.get('planner',{}).get('stats',{})
    low = summary.get('api',{})
    print(run.name,summary['status'],summary['result'],summary['game_seconds'],low,stats,flush=True)
    if summary['status'] != 'completed' or summary.get('failure'):
        raise RuntimeError('Game did not finish')
    for name in ('game.SC2Replay','events.jsonl','decisions.csv','report.json'):
        if not (run / name).stat().st_size:
            raise RuntimeError('Missing results: ' + name)
    if not stats.get('accepted') or not low.get('responses'):
        raise RuntimeError('No accepted plan or no Qwen response')
    if not any(r['model']=='qwen3:8b' and r['plan_id'] and r['status']=='orders_submitted'
               for r in csv.DictReader((run/'decisions.csv').open(encoding='utf-8-sig'))):
        raise RuntimeError('Check plan execution')


def validate_quality(run, stage):
    validate(run)
    s = json.loads((run/'summary.json').read_text())
    low = s['telemetry']['models']['jev']
    if stage in ('smoke','pilot'):
        if low['responses']/low['requests'] < .95 or low['latency_ms']['p95'] >= 2500:
            raise RuntimeError(f'Check Qwen response rate and latency before continuing: {run}')
    with (EXP/'analysis/audit.csv').open(encoding='utf-8-sig') as f:
        item = next(r for r in csv.DictReader(f) if r['stage']==stage and r['seed']==run.name[5:])
    if (item['replay_match']!='True' or item['log_issues']!='0' or item['settings_ok']!='True'
            or int(item['astra_advanced'])==0 or int(item['qwen_advanced'])==0):
        raise RuntimeError(f'Check game logs and replay: {run}')


def refresh():
    for script in ('collect.py','audit.py'):
        subprocess.run([str(ROOT/'Jev_Star/.venvs/macro/bin/python'),'-B',str(EXP/script)],check=True)


def execute(target):
    refresh()
    for stage,seeds in [('smoke',[1]), ('pilot',[1000]), ('series',range(1001,1011))]:
        for seed in seeds:
            run = EXP/stage/f'seed_{seed}'
            if not (run/'summary.json').is_file():
                if stage=='smoke' and target!='smoke':
                    raise RuntimeError('The initial test is required')
                launch(stage,seed,run)
                refresh()
            validate_quality(run,stage)
        print('Verified',stage,flush=True)
        if stage==target:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['smoke','pilot','series'])
    stage=parser.parse_args().stage
    with (EXP/'.play.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(stage)
