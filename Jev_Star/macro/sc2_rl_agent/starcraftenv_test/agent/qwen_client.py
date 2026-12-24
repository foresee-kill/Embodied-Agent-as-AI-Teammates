"""Per-game local Qwen inference on the server's existing qwen3:8b weights."""

import asyncio
import json
import os
import secrets
import subprocess
import time
from pathlib import Path

import httpx
import portpicker

from .jev_agent import JevClient, JevError, QUESTION


def select_gpu():
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        return os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0]
    rows = subprocess.check_output([
        'nvidia-smi', '--query-gpu=uuid,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True)
    devices = []
    for row in rows.splitlines():
        uuid, free, usage = row.split(', ')
        if int(free) >= 8192:
            devices.append((int(usage), -int(free), uuid))
    if not devices:
        raise RuntimeError('Qwen needs a GPU with about 8 GiB available.')
    return min(devices)[2]


class QwenClient(JevClient):
    # Inherit the prompt, state and candidate construction used by the JEV policy.
    def __init__(self, output, model, timeout):
        self.model = model
        self.timeout = timeout
        root = Path(__file__).resolve().parents[5] / 'qwen'
        binary = root / 'bin' / 'llama-b12631'
        loader = root / 'syslibs' / 'ld-linux-x86-64.so.2'
        libraries = f"{root}/syslibs:{binary}:{root}/cudalibs"
        path = Path(os.getenv('SC2_QWEN_GGUF', root / 'qwen3-8b-q4_k_m.gguf'))
        if model != 'qwen3:8b':
            raise ValueError('The bundled Qwen policy uses --model qwen3:8b')
        if not path.is_file():
            raise RuntimeError(f'Missing local model: {path}')
        port = portpicker.pick_unused_port()
        url = f'http://127.0.0.1:{port}'
        token = secrets.token_urlsafe(32)
        headers = {'Authorization': f'Bearer {token}'}
        env = dict(CUDA_VISIBLE_DEVICES=select_gpu(), LLAMA_API_KEY=token,
                   GGML_BACKEND_PATH=str(binary / 'libggml-cuda.so'), PATH=os.environ['PATH'])
        args = [str(loader), '--library-path', libraries, str(binary / 'llama-server'),
                '--model', path, '--alias', model, '--host', '127.0.0.1', '--port', str(port),
                '--parallel', '1', '--ctx-size', '16384', '--n-gpu-layers', '99', '--threads', '4',
                '--reasoning', 'off', '--no-webui', '--offline']
        with (output / 'llama.log').open('x') as log:
            self.server = subprocess.Popen(args, env=env, cwd=binary, stdout=log, stderr=log,
                                           stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 900
            with httpx.Client(headers=headers, trust_env=False, timeout=2) as startup:
                while self.server.poll() is None and time.monotonic() < deadline:
                    try:
                        if startup.get(url + '/health').status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.3)
                else:
                    raise RuntimeError('Qwen startup failed. See llama.log in the run directory.')
                # Warm up a full prompt batch before the first timed SC2 decision.
                startup.post(url + '/v1/chat/completions', timeout=30, json={
                    'model': model,
                    'messages': [{'role': 'user', 'content': ' x' * 2048 + ' /no_think'}],
                    'max_tokens': 1,
                }).raise_for_status()
            self.http = httpx.AsyncClient(base_url=url, headers=headers, trust_env=False, timeout=timeout)
        except BaseException:
            self._stop()
            raise

    def _stop(self):
        if self.server.poll() is None:
            self.server.terminate()
            try:
                self.server.wait(timeout=6)
            except subprocess.TimeoutExpired:
                self.server.kill()
                self.server.wait()

    async def close(self):
        try:
            await self.http.aclose()
        finally:
            self._stop()

    def payload(self, state, choices):
        payload = super().payload(state, choices)
        payload['questions'][QUESTION]['instructions'] += (
            ' Candidates already passed the resource and prerequisite checks.'
            ' Keep Nexus worker production active when below the worker target.'
            ' Build supply and production facilities in time and use them to grow the army.'
            ' Reply with JSON containing one integer action_id from criteria. /no_think'
        )
        return payload

    async def choose(self, payload):
        question = payload['questions'][QUESTION]
        criteria = question['criteria']
        # Keep current resources and legal actions adjacent for the local model.
        state = dict(payload['state'])
        for field in ('resource', 'supply_forecast', 'execution_directive'):
            if field in state:
                state[field] = state.pop(field)
        state['criteria'] = criteria
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['action_id'],
                  'properties': {'action_id': {'type': 'integer', 'enum': [int(k) for k in criteria]}}}
        body = {
            'model': self.model, 'temperature': 0, 'max_tokens': 24,
            'messages': [
                {'role': 'system', 'content': question['instructions']},
                {'role': 'user', 'content': json.dumps(state, separators=(',', ':')) +
                 '\nDecide from the CURRENT state. Recent outcomes are history, not examples.'
                 ' If needs_supply is true and 19 is offered, prioritize BUILD PYLON (19).'
                 ' Follow the active execution directive when safe. Keep training Probes (0)'
                 ' if needed. Get a Gateway (22) for army production when possible.'
                 ' Use 71 only if a specific wait is necessary. /no_think'},
            ],
            'response_format': {'type': 'json_schema', 'json_schema': {
                'name': 'macro_action', 'strict': True, 'schema': schema}},
        }
        try:
            response = await asyncio.wait_for(self.http.post('/v1/chat/completions', json=body), self.timeout)
        except (asyncio.TimeoutError, httpx.TimeoutException):
            raise JevError('request_timeout') from None
        except httpx.HTTPError:
            raise JevError('qwen_transport_error') from None
        if response.status_code != 200:
            raise JevError(f'qwen_http_{response.status_code}', response.status_code)
        try:
            data = response.json()
            answer = json.loads(data['choices'][0]['message']['content'])
            action = answer['action_id']
            if type(action) is not int or str(action) not in criteria:
                raise ValueError('invalid choice')
            return {'model': self.model, 'answer': {'type': 'choice', 'choice': str(action)},
                    'usage': {'input_tokens': data['usage']['prompt_tokens'],
                              'output_tokens': data['usage']['completion_tokens']}}
        except (KeyError, IndexError, TypeError, ValueError):
            raise JevError('invalid_qwen_response') from None
