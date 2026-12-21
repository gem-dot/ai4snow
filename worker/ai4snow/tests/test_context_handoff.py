import json,tempfile,time,unittest
from dataclasses import replace
from pathlib import Path
from fastapi.testclient import TestClient
from agent.api import create_app
from agent.config import CONFIG
from agent.llm import MockLLM,LLMResult

class HandoffTests(unittest.TestCase):
 def test_completion_is_durable_and_isolated(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp); cfg=replace(CONFIG,db_path=root/'db.sqlite',trace_path=root/'trace.jsonl')
   folder=root/'run';(folder/'review').mkdir(parents=True)
   (folder/'review'/'pressure_curve_metrics.json').write_text(json.dumps({'sync_score':100,'correlation':1,'rmse':0,'turn_count':2,'analysis_window_start':0,'analysis_window_end':89}))
   mock=MockLLM([LLMResult('已读取真实指标',[],5)]); app=create_app(cfg,mock)
   with TestClient(app) as client:
    app.state.store.create_job('t1','video');app.state.store.update_job('t1','running',run_dir=str(folder))
    app.state.store.register_analysis('r1','s1','t1','分析这个视频','test.mp4')
    app.state.store.update_job('t1','completed')
    for i in range(60):
     a=client.get('/api/agent/sessions/s1/analyses').json()['analyses'][0]
     if a['state'] in ('completed','failed'): break
     time.sleep(.1)
    self.assertEqual(a['state'],'completed',a)
    self.assertIn('sync_score',a['answer']);self.assertEqual(len(mock.inputs),1)
    for i in range(3): self.assertEqual(client.get('/api/agent/sessions/s1/analyses').json()['analyses'][0]['result_message_id'],'r1')
    self.assertEqual(client.get('/api/agent/sessions/s2/analyses').json()['analyses'],[])
    self.assertEqual(client.post('/api/agent/chat',json={'session_id':'s2','task_id':'t1','message':'分析视频'}).status_code,403)
   with TestClient(create_app(cfg,MockLLM([]))) as client:
    self.assertEqual(client.get('/api/agent/sessions/s1/analyses').json()['analyses'][0]['state'],'completed')
 def test_running_status_no_model_and_corrupt_result_fails(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp); cfg=replace(CONFIG,db_path=root/'db.sqlite',trace_path=root/'trace.jsonl')
   folder=root/'run';(folder/'review').mkdir(parents=True)
   (folder/'review'/'pressure_curve_metrics.json').write_text('{broken')
   mock=MockLLM([]);app=create_app(cfg,mock)
   with TestClient(app) as client:
    app.state.store.create_job('t','v');app.state.store.update_job('t','running',run_dir=str(folder))
    app.state.store.register_analysis('r','s','t','分析视频')
    for _ in range(3):
     result=client.post('/api/agent/chat',json={'session_id':'s','message':'现在分析到哪里了？'}).json()
     self.assertEqual(result['token_usage'],0)
    self.assertEqual(len(mock.inputs),0)
    app.state.store.update_job('t','completed')
    for _ in range(40):
     state=app.state.store.analyses('s')[0]
     if state['state']=='failed': break
     time.sleep(.1)
    self.assertEqual(state['state'],'failed')
    self.assertIsNone(state['answer'])
 def test_explicit_task_beats_latest(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp); cfg=replace(CONFIG,db_path=root/'db.sqlite',trace_path=root/'trace.jsonl')
   app=create_app(cfg,MockLLM([LLMResult('你好',[])]))
   with TestClient(app) as client:
    for tid in ('first','second'):
     app.state.store.create_job(tid,tid+'.mp4')
     app.state.store.register_analysis('req-'+tid,'s',tid,'分析视频')
    result=client.post('/api/agent/chat',json={'session_id':'s','task_id':'first','message':'你好'})
    self.assertEqual(result.status_code,200)
    self.assertEqual(result.json()['task_id'],'first')
    result=client.post('/api/agent/chat',json={'session_id':'s','task_id':'first','message':'分析进度'})
    self.assertEqual(result.json()['task_id'],'first')
    result=client.post('/api/agent/chat',json={'session_id':'other','task_id':'first','message':'分析进度'})
    self.assertEqual(result.status_code,403)
 def test_failed_task_never_claimed(self):
  with tempfile.TemporaryDirectory() as tmp:
   from agent.store import AgentStore
   store=AgentStore(Path(tmp)/'db')
   store.create_job('t','v');store.register_analysis('r','s','t','分析')
   store.request_cancel('t');self.assertIsNone(store.claim_ready_analysis());self.assertEqual(store.analyses('s')[0]['state'],'cancelled')

if __name__=='__main__':unittest.main()
