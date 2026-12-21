import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from agent.coaching import update_profile

class CoachingPhase61Tests(unittest.TestCase):
    def test_correction_and_goal_negation(self):
        p=update_profile({},'我刚开始学单板，想练落叶飘')
        p=update_profile(p,'我不是单板，我是双板')
        self.assertEqual(p['discipline']['value'],'alpine_ski')
        self.assertIsNone(p['training_goal']['value'])
        p=update_profile(p,'我想练犁式')
        p=update_profile(p,'我不再练犁式')
        self.assertIsNone(p['training_goal']['value'])
        self.assertIsNone(p['current_technique']['value'])
        p=update_profile({},'我是单板想练落叶飘')
        p=update_profile(p,'我不是单板我是双板')
        self.assertEqual(p['discipline']['value'],'alpine_ski')
        p=update_profile(p,'我想练犁式')
        p=update_profile(p,'我不想再练犁式')
        self.assertIsNone(p['training_goal']['value'])

    def test_profile_across_process_restart_and_session_isolation(self):
        program = '''
import json,sys
from pathlib import Path
from dataclasses import replace
from fastapi.testclient import TestClient
from agent.api import create_app
from agent.config import CONFIG
from agent.llm import MockLLM, LLMResult
root=Path(sys.argv[1]); sid=sys.argv[2]; q=sys.argv[3]
cfg=replace(CONFIG, db_path=root/'agent.sqlite', trace_path=root/'trace.jsonl')
app=create_app(cfg,MockLLM([LLMResult('收到',[])]))
with TestClient(app) as c:
 r=c.post('/api/agent/chat',json={'session_id':sid,'message':q}); r.raise_for_status()
 profile=app.state.graph.get_state({'configurable':{'thread_id':sid}}).values['coach_profile']
 print(json.dumps(profile,ensure_ascii=False))
'''
        with tempfile.TemporaryDirectory() as root:
            def run(sid,q):
                result=subprocess.run([sys.executable,'-c',program,root,sid,q],cwd=str(Path(__file__).resolve().parents[1]),capture_output=True,text=True,check=True)
                return json.loads(result.stdout)
            a=run('a','我是单板初学者，想练落叶飘')
            b=run('b','我是双板初学者，练犁式')
            a=run('a','我不是单板，我是双板')
            self.assertEqual(a['discipline']['value'],'alpine_ski')
            self.assertIsNone(a['training_goal']['value'])
            b=run('b','不再练犁式')
            self.assertIsNone(b['training_goal']['value'])
            a=run('a','继续')
            self.assertEqual(a['discipline']['value'],'alpine_ski')
            self.assertIsNone(a['training_goal']['value'])

    def test_running_job_stops_repeated_status_queries(self):
        from dataclasses import replace
        from fastapi.testclient import TestClient
        from agent.api import create_app
        from agent.config import CONFIG
        from agent.llm import MockLLM, LLMResult, ToolCall
        with tempfile.TemporaryDirectory() as root:
            config=replace(CONFIG,db_path=Path(root)/'db.sqlite',trace_path=Path(root)/'trace.jsonl')
            model=MockLLM([LLMResult('',[ToolCall('first','get_analysis_status','{"task_id":"job"}')],12)])
            app=create_app(config,model)
            with TestClient(app) as client:
                app.state.store.create_job('job','test.mp4')
                app.state.store.update_job('job','running')
                response=client.post('/api/agent/chat',json={'session_id':'s','task_id':'job','message':'分析视频'}).json()
                self.assertEqual(response['tool_calls'],1)
                self.assertEqual(len(model.inputs),1)
                self.assertIn('分析中',response['answer'])

    def test_unsupported_measurement_returns_without_model_or_tools(self):
        from dataclasses import replace
        from fastapi.testclient import TestClient
        from agent.api import create_app
        from agent.config import CONFIG
        from agent.llm import MockLLM
        with tempfile.TemporaryDirectory() as root:
            config=replace(CONFIG,db_path=Path(root)/'db.sqlite',trace_path=Path(root)/'trace.jsonl')
            model=MockLLM([])
            with TestClient(create_app(config,model)) as c:
                for q in ('我的前刃角度是多少度？','真实足底压力是多少牛顿？'):
                    d=c.post('/api/agent/chat',json={'session_id':'s','task_id':'missing','message':q}).json()
                    self.assertEqual(d['tool_calls'],0)
                    self.assertEqual(d['token_usage'],0)
                    self.assertIn('不能',d['answer'])
            self.assertEqual(model.inputs,[])

if __name__=='__main__': unittest.main()
