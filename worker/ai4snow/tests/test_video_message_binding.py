import tempfile,unittest
from pathlib import Path
from agent.store import AgentStore

class MessageBindingTests(unittest.TestCase):
 def test_two_tasks_keep_message_order_and_bindings(self):
  with tempfile.TemporaryDirectory() as root:
   store=AgentStore(Path(root)/'db')
   store.create_job('ta','a');store.create_job('tb','b')
   store.add_message('s','ma','user','视频 A','a.mov')
   store.register_analysis('ma','s','ta','视频 A','a.mov')
   store.add_message('s','m1','user','普通消息')
   store.add_message('s','ra','assistant','回复')
   store.add_message('s','mb','user','视频 B','b.mov')
   store.register_analysis('mb','s','tb','视频 B','b.mov')
   before=store.messages('s');self.assertEqual([m['message_id'] for m in before],['ma','m1','ra','mb'])
   self.assertNotEqual(before[0]['artifact_id'],before[3]['artifact_id'])
   self.assertNotEqual(before[0]['artifact_id'],before[0]['task_id'])
   self.assertEqual(store.artifact_task('s',before[0]['artifact_id']),'ta')
   self.assertIsNone(store.artifact_task('other',before[0]['artifact_id']))
   store.update_job('tb','running');store.update_job('tb','completed')
   store.update_job('ta','running');store.update_job('ta','completed')
   after=AgentStore(Path(root)/'db').messages('s')
   self.assertEqual([(x['message_id'],x['task_id'],x['sequence']) for x in before],[(x['message_id'],x['task_id'],x['sequence']) for x in after])
   self.assertEqual(store.messages('other'),[])
 def test_cancel_does_not_move_message(self):
  with tempfile.TemporaryDirectory() as root:
   s=AgentStore(Path(root)/'db');s.create_job('t','v');s.add_message('s','m','user','video','v.mov');s.register_analysis('m','s','t','video','v.mov')
   before=s.messages('s')[0];s.request_cancel('t');after=s.messages('s')[0]
   self.assertEqual((before['sequence'],before['task_id'],before['artifact_id']),(after['sequence'],after['task_id'],after['artifact_id']))

 def test_chat_response_is_persisted_with_own_sequence(self):
  from dataclasses import replace
  from fastapi.testclient import TestClient
  from agent.api import create_app
  from agent.config import CONFIG
  from agent.llm import MockLLM,LLMResult
  with tempfile.TemporaryDirectory() as root:
   cfg=replace(CONFIG,db_path=Path(root)/'db',trace_path=Path(root)/'trace')
   app=create_app(cfg,MockLLM([LLMResult('你好',[],2)]))
   with TestClient(app) as client:
    client.post('/api/agent/sessions/s/messages',json={'message_id':'m','role':'user','content':'你好'})
    response=client.post('/api/agent/chat',json={'session_id':'s','message_id':'m','message':'你好'})
    self.assertEqual(response.status_code,200)
    self.assertEqual([m['message_id'] for m in client.get('/api/agent/sessions/s/messages').json()['messages']],['m','reply-m'])

 def test_idempotent_and_conflicting_message(self):
  with tempfile.TemporaryDirectory() as root:
   s=AgentStore(Path(root)/'db');a=s.add_message('s','m','user','hi');b=s.add_message('s','m','user','hi')
   self.assertEqual(a['sequence'],b['sequence'])
   with self.assertRaises(ValueError):s.add_message('other','m','user','hi')
