"""No provider or video analysis calls. Real-corpus tests require a local build."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from agent.api import create_app
from agent.config import Config
from agent.llm import LLMResult, MockLLM
from agent.teaching_rag import grounded, lookup
from rag.api import app
from rag.chunk import pack
from rag.evaluate import EXTENSION, NEGATIVE, evaluate
from rag.index import INDEX, ROOT
from rag.retrieve import local


class Boundaries(unittest.TestCase):
    def test_long_paragraph_no_loss(self):
        source = '无标点' * 230
        pieces = list(pack([source], 100))
        self.assertEqual(''.join(pieces), source)
        self.assertLessEqual(max(map(len, pieces)), 100)

    def test_citation_rejection(self):
        for body in ('unstructured', '{}', '{"answer":"JSBA","ids":["bad"]}',
                     '{"answer":"第99页","ids":["ok"]}', '{"answer":"JSBA","ids":["ok"]}'):
            text, refs = grounded(body, [{'id':'ok','system':'CASI'}])
            self.assertFalse(refs)
            self.assertIn('缺少', text)

    def test_no_evidence_when_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(lookup(Config(root=Path(tmp)), 'CASI 用刃', {}, '')['mode'], 'unavailable')
        with patch('agent.teaching_rag.httpx.post', side_effect=httpx.ReadTimeout('timeout')):
            self.assertFalse(lookup(Config(rag_mode='http'), '单板站姿', {}, '')['hits'])

    def test_bad_request(self):
        with TestClient(app) as client:
            for body in ({'query':' '}, {'query':'转弯','k':6}, {'query':'test','video_path':'foo'}):
                self.assertEqual(client.post('/retrieve',json=body).status_code, 422)


@unittest.skipUnless(INDEX.is_file(), 'run python3 -m rag.build for local integration checks')
class RealIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = local()

    def test_page_mapping_and_columns(self):
        rows = [r for r in self.engine.rows if r['pdf_page'] == 80]
        for lang, printed in [('zh',74),('en',80)]:
            self.assertEqual({r['printed'] for r in rows if r['lang'] == lang}, {printed})
        cues = [r['text'] for r in rows if r['text'].startswith('关键词')]
        self.assertEqual(len(cues), 2)
        self.assertTrue(all(('脚尖侧' in c) != ('脚跟侧' in c) for c in cues))

    def test_lookup_page_coordinates(self):
        for q in ('CASI 中文教材第74页', 'CASI 中文 PDF 第80页', 'CASI 英文第80页'):
            with self.subTest(q=q):
                matches = self.engine.search(q)['hits']
                self.assertEqual({r['pdf_page'] for r in matches}, {80})
                self.assertEqual({r['lang'] for r in matches}, {'en' if '英文' in q else 'zh'})

    def test_extension_targets(self):
        report = evaluate(self.engine, 'bm25', EXTENSION, [])
        self.assertEqual(report['total']['top3'], len(EXTENSION))

    def test_two_systems_need_two_sources(self):
        hits = self.engine.search('对比 CASI 刻滑和 JSBA 二级短弯考核')['hits']
        self.assertEqual({h['system'] for h in hits}, {'CASI', 'JSBA'})
        text = json.dumps({'answer':'只给一方依据','ids':[hits[0]['id']]})
        self.assertFalse(grounded(text, hits)[1])

    def test_feedback_content(self):
        hits = self.engine.search('落叶飘换方向总停')['hits']
        self.assertIn('避免在改变方向时停止',hits[0]['text'])
        self.assertNotIn('vector', hits[0])

    def test_jsba_rowspan(self):
        self.assertEqual(len(self.engine.badges), 12)
        hits = self.engine.search('JSBA 二级短弯')['hits']
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]['grade'], 2)
        self.assertIn('抜重', hits[0]['text'])

    def test_negative_and_system_filter(self):
        for q in NEGATIVE:
            with self.subTest(q=q):
                self.assertFalse(self.engine.search(q)['hits'])
        self.assertFalse(self.engine.search('JSBA 二级短弯',system='CASI')['hits'])
        self.assertFalse(self.engine.search('CASI 站姿',discipline='alpine_ski')['hits'])

    def test_targets(self):
        report = evaluate(self.engine, 'bm25')
        self.assertEqual(report['total']['top3'], report['total']['n'])

    def test_hybrid_and_failure_fallback(self):
        with patch.object(self.engine, 'dense', True), patch('rag.retrieve.embed', side_effect=OSError):
            self.assertEqual(self.engine.search('CASI 站姿', mode='hybrid')['mode'], 'bm25_fallback')
        if self.engine.dense:
            self.assertEqual(self.engine.search('CASI 用刃',mode='hybrid')['mode'],'hybrid')

    def test_retrieval_api(self):
        with TestClient(app) as client:
            self.assertEqual(client.get('/health').json()['counts']['ja'],12)
            d = client.post('/retrieve',json={'query':'二级短弯','system':'JSBA'}).json()
            self.assertEqual(d['hits'][0]['grade'],2)

    def chat(self, message, text, mode='local'):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            config = Config(root=ROOT, db_path=d/'db.sqlite', trace_path=d/'log', input_dir=d,
                            rag_mode=mode, api_key='')
            mock = MockLLM([LLMResult(text, [], 10)])
            with TestClient(create_app(config, mock)) as client:
                out = client.post('/api/agent/chat',json={'message':message})
                self.assertEqual(out.status_code,200,out.text)
            self.assertNotIn('避免在改变方向时停止', (d/'log').read_text())
            return out.json(), mock.inputs

    def test_agent_renders_only_verified_citation(self):
        out, calls = self.chat('CASI 落叶飘换方向总停', json.dumps({
            'answer':'先关注换向时的压力调节。','ids':['casi-zh-2019-80-0']}))
        self.assertIn('避免在改变方向时停止',str(calls))
        self.assertIn('书页 74',out['answer'])
        self.assertIn('PDF 第 80 页',out['answer'])
        self.assertEqual(out['validation']['facts'],[])
        self.assertNotIn('避免在改变方向时停止',str(out['trace']))

    def test_agent_bad_source(self):
        out, _ = self.chat('CASI 用刃', '{"answer":"伪造内容","ids":["fake"]}')
        self.assertNotIn('伪造内容',out['answer'])
        self.assertIn('缺少',out['answer'])

    def test_agent_missing_page(self):
        out, calls = self.chat('JSBA 教程第90页讲什么？','不能出现')
        self.assertIn('尚未收录',out['answer'])
        self.assertFalse(calls)

    def test_measurement_stays_separate(self):
        out, calls = self.chat('CASI 我的视频足底压力是多少牛顿','不能出现')
        self.assertIn('不能',out['answer'])
        self.assertFalse(calls)

    def test_agent_off(self):
        out, calls = self.chat('CASI 落叶飘换方向总停','普通教学',mode='off')
        self.assertEqual(out['answer'],'普通教学')
        self.assertNotIn('casi-zh-',str(calls))

    def test_manual_coverage_and_pagination(self):
        if not self.engine.manual:
            self.skipTest('local JSBA excerpt not installed')
        rows = [self.engine.rows[i] for i in self.engine.manual]
        pages = set(range(6, 30)) | {34,35} | set(range(94,124))
        self.assertEqual({r['printed'] for r in rows}, pages - {25})
        self.assertEqual(len(rows), 55)
        for pdf_page, expected in [(2,[6,7]), (11,[24]), (14,[34,35]), (15,[94,95]), (29,[122,123])]:
            result = self.engine.search(f'JSBA PDF 第{pdf_page}页')
            self.assertEqual([r['printed'] for r in result['hits']], expected)

    def test_manual_no_cross_source(self):
        if not self.engine.manual:
            self.skipTest('local JSBA excerpt not installed')
        for system in ('CASI','JSBA'):
            hits = self.engine.search(f'{system} 中文第24页')['hits']
            self.assertEqual({h['system'] for h in hits}, {system})
        for query in ['JSBA 第25页','JSBA 教程第30页','JSBA 书页93页','JSBA 2025新版压力刻滑',
                      'JSBA 双板刻滑', 'JSBA 我的视频压力如何', 'JSBA 天气预报']:
            with self.subTest(query=query):
                self.assertFalse(self.engine.search(query)['hits'])

    def test_manual_caption_order(self):
        if not self.engine.manual:
            self.skipTest('local JSBA excerpt not installed')
        page = self.engine.search('JSBA 书页123页')['hits'][0]['text']
        self.assertLess(page.index('一顺竞技式'), page.index('开放弯'))
        self.assertLess(page.index('开放弯'), page.index('八字自由式'))
        self.assertLess(page.index('八字自由式'), page.index('收缩双腿'))

    def test_compare_manual_topics(self):
        if not self.engine.manual:
            self.skipTest('local JSBA excerpt not installed')
        hits = self.engine.search('JSBA 引申与团展的区别')['hits']
        self.assertTrue({'引申刻滑','团展刻滑'} <= {h['title'] for h in hits})
        self.assertEqual({h['kind'] for h in hits}, {'manual'})

    def test_agent_manual_reference(self):
        if not self.engine.manual:
            self.skipTest('local JSBA excerpt not installed')
        out, calls = self.chat('JSBA 压力小回转怎么练', json.dumps({
            'answer':'关注小回转节奏。', 'ids':['jsba-manual-zh-122']}))
        self.assertIn('肌肉的紧张', str(calls))
        self.assertIn('书页 122，PDF 第 29 页', out['answer'])
        self.assertIn('中文节选', out['answer'])
        self.assertNotIn('考级标准', out['answer'])
        self.assertEqual(out['validation']['facts'], [])

    def test_badge_id_rejected_for_manual_question(self):
        if not self.engine.manual:
            self.skipTest('local JSBA excerpt not installed')
        out, _ = self.chat('JSBA 反弓和倾倒', json.dumps({
            'answer':'错误归因', 'ids':['jsba-badge-2-0']}))
        self.assertNotIn('错误归因', out['answer'])
        self.assertIn('缺少可核验', out['answer'])
