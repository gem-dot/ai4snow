"""Exercise real localhost retrieval, ASGI chat and a scripted generation boundary."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from agent.api import create_app
from agent.config import Config
from agent.llm import LLMResult, MockLLM
from rag.retrieve import local


def run():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        config = Config(db_path=root/'test.sqlite', input_dir=root, trace_path=root/'trace.jsonl',
                        api_key='', rag_mode='http')
        responses = [
            LLMResult(json.dumps({'answer':'换向时留意压力和板刃角度。','ids':['casi-zh-2019-80-0']}), []),
            LLMResult(json.dumps({'answer':'考察加压和减压。','ids':['jsba-badge-2-0']}), []),
        ]
        cases = [
            ('CASI 落叶飘换方向总停','书页 74','避免在改变方向时停止'),
            ('JSBA 二级短弯看什么','2級','抜重'),
        ]
        if local().manual:
            responses.append(LLMResult(json.dumps({
                'answer': '手册以身体轴的倾斜说明倾倒。', 'ids': ['jsba-manual-zh-24']
            }), []))
            cases.append(('JSBA 倾倒与反弓有什么区别', '书页 24，PDF 第 11 页', '身体轴的倾斜'))
        model = MockLLM(responses)
        with TestClient(create_app(config, model)) as client:
            for n, (question, expected, phrase) in enumerate(cases):
                response = client.post('/api/agent/chat', json={'message':question,'session_id':f'probe-{n}'})
                result = response.raise_for_status().json()
                assert expected in result['answer'] and phrase in str(model.inputs[n])
                assert not result['validation']['facts']
                assert 'bm25' in str(result['trace']) or 'badge' in str(result['trace'])
                print(question, result['answer'])


if __name__ == '__main__':
    server = subprocess.Popen([sys.executable,'-m','uvicorn','rag.api:app','--host','127.0.0.1',
                               '--port','8767','--log-level','warning'])
    try:
        with httpx.Client(trust_env=False, timeout=3) as client:
            for attempt in range(50):
                if server.poll() is not None:
                    raise RuntimeError('Cannot start local test server on port 8767')
                try:
                    health = client.get('http://127.0.0.1:8767/health').raise_for_status().json()
                    if 'counts' in health and server.poll() is None:
                        break
                except httpx.ConnectError:
                    time.sleep(.1)
            else:
                raise RuntimeError('Retrieval server did not start')
        print(health)
        run()
    finally:
        server.terminate()
        server.wait(timeout=10)
