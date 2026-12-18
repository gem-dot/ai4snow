import json,tempfile,time,unittest
from pathlib import Path
from dataclasses import replace
from fastapi.testclient import TestClient
from agent.api import create_app
from agent.config import CONFIG
from agent.llm import MockLLM,LLMResult

class ReferenceContextTests(unittest.TestCase):
 def test_roles_and_guarded_comparison(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t); cfg=replace(CONFIG,root=root,db_path=root/'db',trace_path=root/'trace')
   app=create_app(cfg,MockLLM([]))
   with TestClient(app) as c:
    for tid in ('a','b'):
     out=root/'output'/tid;(out/'review').mkdir(parents=True)
     (out/'review'/'pressure_curve_metrics.json').write_text(json.dumps({'correlation':1,'rmse':0,'sync_score':100,'turn_count':1}))
     (out/(tid+'_overlay.mp4')).write_bytes(b'fixture')
     app.state.store.create_job(tid,tid);app.state.store.update_job(tid,'running',run_dir=str(out));app.state.store.update_job(tid,'completed')
     app.state.store.add_message('s','m'+tid,'user',tid,tid+'.mp4');app.state.store.register_analysis('m'+tid,'s',tid,tid,tid+'.mp4')
    ma,mb=app.state.store.messages('s'); a,b=ma['artifact_id'],mb['artifact_id']
    self.assertEqual(c.put('/api/agent/sessions/other/video-context',json={'role':'reference','artifact_id':a}).status_code,400)
    for role,asset in [('reference',a),('target',b)]: self.assertEqual(c.put('/api/agent/sessions/s/video-context',json={'role':role,'artifact_id':asset}).status_code,200)
    result=c.post('/api/agent/chat',json={'session_id':'s','message':'比较这两段视频'}).json()
    self.assertIn('尚未实现',result['answer']);self.assertEqual(result['token_usage'],0)
    self.assertTrue(any(x['event']=='comparison_context' and x['ok'] for x in result['trace']))
    (root/'output'/'a'/'review'/'pressure_curve_metrics.json').write_text('{bad')
    bad=c.post('/api/agent/chat',json={'session_id':'s','message':'比较这两段视频'}).json()
    self.assertIn('无效',bad['answer'])
    (root/'output'/'a'/'review'/'pressure_curve_metrics.json').write_text(json.dumps({'correlation':1,'rmse':0,'sync_score':100}))
    c.put('/api/agent/sessions/s/video-context',json={'role':'target','artifact_id':a})
    self.assertIn('不同',c.post('/api/agent/chat',json={'session_id':'s','message':'比较这两段视频'}).json()['answer'])
    c.put('/api/agent/sessions/s/video-context',json={'role':'reference','artifact_id':None})
    self.assertIsNone(c.get('/api/agent/sessions/s/video-context').json()['reference_artifact_id'])
 def test_two_handoffs_independent(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);cfg=replace(CONFIG,root=root,db_path=root/'db',trace_path=root/'trace')
   app=create_app(cfg,MockLLM([LLMResult('ok',[],1),LLMResult('ok',[],1)]))
   with TestClient(app):
    for tid in ('a','b'):
     out=root/tid;(out/'review').mkdir(parents=True)
     (out/'review'/'pressure_curve_metrics.json').write_text(json.dumps({'correlation':1,'rmse':0,'sync_score':100,'turn_count':1}))
     app.state.store.create_job(tid,tid);app.state.store.update_job(tid,'running',run_dir=str(out))
     app.state.store.add_message('s','m'+tid,'user','视频'+tid,tid+'.mp4');app.state.store.register_analysis('m'+tid,'s',tid,'视频'+tid,tid+'.mp4')
    for tid in ('b','a'): app.state.store.update_job(tid,'completed')
    for i in range(100):
     rows=app.state.store.analyses('s')
     if all(x['state'] in ('completed','failed') for x in rows):break
     time.sleep(.1)
    self.assertEqual([x['state'] for x in rows],['completed','completed'])
    for row in rows:self.assertIn('任务 '+row['task_id'],row['answer'])
    self.assertEqual(len([m for m in app.state.store.messages('s') if m['role']=='assistant']),2)

if __name__=='__main__':unittest.main()
