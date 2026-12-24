import os
import asyncio
import json
from pathlib import Path
import secrets
import sys
import httpx
from sc2_rl_agent.starcraftenv_test import run_jev
from sc2_rl_agent.starcraftenv_test.agent.astra_planner import PLAN_SCHEMA

plan = {
    'objective':'SIMULATED PLANNER for integration check: grow economy',
    'goals':[{'action_id':0,'target':19},{'action_id':19,'target':2}],
    'worker_target':19, 'base_target':1, 'allowed_spending_actions':[0,19],
    'reserve_for_action':None, 'reserve_after_workers':0, 'army_posture':'defend',
    'attack_min_army':20, 'retreat_below_army':10, 'min_posture_seconds':10,
    'guidance':'Train probes and build pylons for supply.',
    'priority_action':0, 'production_priority':[0,19], 'army_target_id':None,
}
key = secrets.token_hex(30)
os.environ['OPENAI_API_KEY']=key
actual_send = httpx.AsyncClient.send

async def send(self,request,**kwargs):
    if request.url.host == '127.0.0.1':
        return await actual_send(self,request,**kwargs)
    assert str(request.url) == 'https://token.xiexy.net/responses'
    assert request.headers['authorization']=='Bearer '+key
    body=json.loads(request.content)
    assert body['model']=='gpt-6-astra' and body['store'] is False
    assert body['text']['format']['schema']==PLAN_SCHEMA and body['text']['format']['strict']
    assert 'action_catalog' in json.loads(body['input'])
    await asyncio.sleep(0.4)
    return httpx.Response(200,json={'status':'completed', 'output':[{
        'type':'message', 'content':[{'type':'output_text','text':json.dumps(plan)}]}],
        'usage':{'input_tokens':0,'output_tokens':0}},request=request)

httpx.AsyncClient.send=send
rc=run_jev.main()
folder=Path(sys.argv[sys.argv.index('--output-dir')+1])
(folder/'SIMULATED_PLANNER.txt').write_text('Local Qwen3-8B and SC2. Simulated high-level plan. No Astra API calls.\n')
assert all(key.encode() not in p.read_bytes() for p in folder.rglob('*') if p.is_file())
print('mock credential absent from run directory')
sys.exit(rc)
