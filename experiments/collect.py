"""Rebuild per-game, per-call and economic tables for completed LZJ experiments."""
import csv
import hashlib
import json
import os
import statistics as stats
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parent
OUT = EXP / 'analysis'
os.umask(0o077)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_table(name, rows):
    if not rows:
        return
    target = OUT / name
    temp = target.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        fieldnames = list(dict.fromkeys(k for row in rows for k in row))
        table = csv.DictWriter(f, fieldnames=fieldnames)
        table.writeheader()
        table.writerows(rows)
    temp.replace(target)


def safe_pct(a, b):
    return round(100*a/b, 3) if b else None


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def collect(folder, summary, calls, snapshots, plans):
    run = read(folder/'run.json')
    seed = run['seed']
    key = dict(stage=folder.parent.name,seed=seed)
    roles = {'jev':'qwen', 'astra':'astra'}
    models = summary['telemetry']['models']
    requested = {}
    reported = set()
    metrics = Counter()
    first_attack = None
    first_expand = None
    first_plan = None
    heartbeat = []
    errors = Counter()
    payloads = {}
    with (folder/'events.jsonl').open() as events:
        for line in events:
            e = json.loads(line)
            kind = e['event']
            t = round(e.get('game_seconds') or 0,3)
            rid = e.get('request_id')
            if kind == 'heartbeat':
                heartbeat.append(dict(**key,game_s=t,**e['economy'],
                                      bases=e['structures'].get('NEXUS',0),
                                      units=json.dumps(e['units']),structures=json.dumps(e['structures'])))
            if kind in ('api_error','planner_error'):
                errors[str(e.get('error',kind))[:100]] += 1
            if kind == 'planner_request':
                requested[rid] = e['payload'].get('triggers',[])
            if kind == 'planner_response' and e.get('provider_model'):
                reported.add(e['provider_model'])
            if kind == 'plan_accepted':
                plan = e['plan']
                if first_plan is None:
                    first_plan = t
                plans.append(dict(**key,plan_id=rid,accepted_game_s=t,
                                  triggers=','.join(requested[rid]),latency_ms=round(e['latency_ms'],2),
                                  objective=plan['objective'],guidance=plan['guidance'],
                                  workers_target=plan['worker_target'],base_target=plan['base_target'],
                                  army_posture=plan['army_posture'],attack_min=plan['attack_min_army'],
                                  retreat_below=plan['retreat_below_army'],goals=json.dumps(plan['goals']),
                                  allowed_spending=json.dumps(plan['allowed_spending_actions'])))
            if kind == 'request':
                payload = e['payload']
                state = payload['state']
                criteria = payload['questions']['next_macro_action']['criteria']
                directive = (state.get('execution_directive') or {}).get('action_id')
                options = state.get('strategy_status',{}).get('base_available_actions',[])
                payloads[rid] = dict(candidates=len(criteria),base_candidates=len(options) or None,
                                     directive=directive,available=','.join(criteria))
            if kind == 'action':
                aid = e['action_id']
                ordered = e.get('orders_submitted',0)>0
                metrics['wait'] += int(aid==71)
                metrics['ordered'] += int(ordered)
                metrics['planned_orders'] += int(ordered and bool(e.get('execution_plan_id')))
                if aid==64 and (e.get('intent_applied') or ordered) and first_attack is None:
                    first_attack = t
                if aid==21 and ordered and first_expand is None:
                    first_expand = t
    snapshots.extend(heartbeat)
    with (folder/'decisions.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            role = roles[row['owner']]
            req_info = payloads.get(int(row['request_id']),{}) if role=='qwen' else {}
            calls.append(dict(**key,role=role,**row,**req_info))
    with folder.with_suffix('.gpu.csv').open() as f:
        gpu = list(csv.DictReader(f))
    acts = summary['actions']
    planner = summary['planner']['stats']
    game = dict(**key,run_id=summary['run_id'],map=run['map'],race=run['opponent_race'],
                difficulty=run['difficulty'],result=summary['result'],game_s=round(summary['game_seconds'],2),
                wall_s=round(summary['wall_seconds'],2),model=run['model'],planner_model=run['planner_model'],
                returned_model=','.join(sorted(reported)),plans_accepted=planner.get('accepted',0),
                first_plan_game_s=first_plan,decisions=acts.get('decisions_executed',0),
                wait=metrics['wait'],wait_pct=safe_pct(metrics['wait'],acts.get('decisions_executed',0)),
                orders=acts.get('orders_submitted',0),ordered_decisions=metrics['ordered'],
                ordered_under_plan=metrics['planned_orders'],plan_switch_discards=acts.get('plan_changed_discards',0),
                first_attack_game_s=first_attack,first_nexus_order_game_s=first_expand,
                peak_workers=max(h['worker_supply'] for h in heartbeat),
                peak_combat_supply=max(h['ready_army_supply'] for h in heartbeat),
                peak_bases=max(h['bases'] for h in heartbeat),
                gpu=gpu[0]['gpu'],gpu_name=gpu[0]['name'],
                gpu_peak_total_used_mib=max(int(r['used_mib']) for r in gpu),
                gpu_avg_total_util_pct=round(stats.mean(int(r['utilization_pct']) for r in gpu),2),
                errors=json.dumps(dict(errors)),replay_sha256=hash_file(folder/'game.SC2Replay'),
                event_sha256=hash_file(folder/'events.jsonl'))
    for m in (5,10,15):
        if summary['game_seconds'] >= m*60:
            h = next((h for h in reversed(heartbeat) if h['game_s']<=m*60),None)
            if h:
                for k in ('game_s','worker_supply','ready_army_supply','mineral','gas','bases'):
                    game[f'm{m}_{k}'] = h[k]
    for owner,model in models.items():
        role = roles[owner]
        for field in ('requests','responses','errors','cancelled','input_tokens','output_tokens',
                      'cached_input_tokens','reasoning_output_tokens','responses_with_usage'):
            game[f'{role}_{field}'] = model[field]
        for field in ('p50','p95','max'):
            game[f'{role}_{field}_ms'] = model['latency_ms'][field]
    return game


def attempts():
    entries = []
    for f in sorted(EXP.glob('**/summary.json')):
        run = f.parent
        if not (run/'run.json').exists():
            continue
        s = read(f)
        m = s['telemetry']['models']
        row = dict(path=str(run.relative_to(EXP)),stage=run.parent.name,
                   seed=read(run/'run.json')['seed'],status=s['status'],result=s['result'],
                   game_seconds=round(s.get('game_seconds',0),3),reason=(s.get('failure') or {}).get('message',''),
                   accepted=(s.get('planner') or {}).get('stats',{}).get('accepted',0),
                   replay=(run/'game.SC2Replay').is_file())
        for role,owner in [('qwen','jev'),('astra','astra')]:
            for field in ['requests','responses','errors','cancelled','input_tokens','output_tokens']:
                row[f'{role}_{field}']=m[owner].get(field,0)
        entries.append(row)
    write_table('attempts.csv',entries)


def main():
    attempts()
    games, calls, hearts, plans = [], [], [], []
    for stage in ('smoke','pilot','series'):
        for folder in sorted((EXP/stage).glob('seed_*')):
            if not (folder/'report.json').is_file():
                continue
            summary = read(folder/'summary.json')
            if summary['status']=='completed':
                games.append(collect(folder,summary,calls,hearts,plans))
    write_table('games.csv',games)
    write_table('decisions.csv',calls)
    write_table('economy.csv',hearts)
    write_table('plans.csv',plans)
    formal = [g for g in games if g['stage']=='series']
    counts = Counter(g['result'] for g in formal)
    rollup = dict(completed=len(formal),scheduled=10,wins=counts['Victory'],losses=counts['Defeat'],
                  time_limits=counts['Tie'],win_pct=safe_pct(counts['Victory'],len(formal)))
    temp=OUT/'series.tmp'
    temp.write_text(json.dumps(rollup,indent=2))
    temp.replace(OUT/'series.json')
    print('Analysis:',len(games),'games',len(calls),'requests',len(hearts),'samples',rollup)


if __name__ == '__main__':
    main()
