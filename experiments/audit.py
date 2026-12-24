"""Audit completed runs against SC2 replay metadata and recorded model events."""
import csv
import json
from pathlib import Path
from mpyq import MPQArchive
from collect import EXP, OUT, read, write_table


def audit(row):
    p = EXP / row['stage'] / ('seed_' + row['seed'])
    meta = json.loads(MPQArchive(str(p/'game.SC2Replay')).read_file('replay.gamemetadata.json'))
    players = sorted(meta['Players'], key=lambda r: r['PlayerID'])
    result = players[0]['Result']
    cfg = read(p/'run.json')
    s = read(p/'summary.json')
    stats = s['telemetry']['models']
    game = float(row['game_s'])
    max_time = cfg['game_time_limit']
    expected = {'Victory':'Win', 'Defeat':'Loss', 'Tie':'Undecided'}[row['result']]
    valid_result = result==expected and (row['result']!='Tie' or game>=max_time-1)
    reports = read(p/'report.json').get('issues',[])
    movement = {'response':[], 'planner_response':[]}
    with (p/'events.jsonl').open() as f:
        for line in f:
            event = json.loads(line)
            kind = event['event']
            if kind in movement:
                movement[kind].append(event['game_loop'] > event['observation_game_loop'])
    settings_ok = (cfg['seed']==int(row['seed']) and cfg['realtime'] and
                   cfg['policy']=='qwen' and cfg['planner']=='openai' and cfg['plan_mode']=='constrained'
                   and cfg['difficulty']=='VeryHard' and cfg['opponent_race']=='Zerg'
                   and meta['MapName']==cfg['map']+'.SC2Map'
                   and players[0]['AssignedRace']=='Prot' and players[1]['AssignedRace']=='Zerg')
    return dict(stage=row['stage'],seed=row['seed'],result=row['result'],replay_player1=result,
                replay_player2=players[1]['Result'],replay_match=valid_result,game_version=meta['GameVersion'],
                settings_ok=settings_ok,log_issues=len(reports),qwen_advanced=sum(movement['response']),
                astra_advanced=sum(movement['planner_response']),
                qwen_responses=stats['jev']['responses'],astra_responses=stats['astra']['responses'],
                replay_sc2_duration=meta['Duration'],replay_apm=players[0].get('APM'),
                qwen_events_match=len(movement['response'])==stats['jev']['responses'],
                astra_events_match=len(movement['planner_response'])==stats['astra']['responses'])


if __name__=='__main__':
    with (OUT/'games.csv').open(encoding='utf-8-sig') as f:
        results = [audit(row) for row in csv.DictReader(f)]
    write_table('audit.csv',results)
    print('Audit:',[(r['seed'],r['replay_player1'],r['replay_match'],r['settings_ok'],r['log_issues']) for r in results])
