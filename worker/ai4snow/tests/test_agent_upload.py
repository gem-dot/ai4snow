import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient
from agent.api import create_app
from agent.config import CONFIG
from agent.llm import MockLLM


class UploadTests(unittest.TestCase):
    def test_stream_upload_unique_name_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = replace(CONFIG, root=root, input_dir=root/'input', db_path=root/'db.sqlite', trace_path=root/'trace.jsonl')
            with TestClient(create_app(cfg, MockLLM([]))) as client:
                headers={'content-type':'application/octet-stream','x-video-extension':'.mp4'}
                payload=b'\x00\x00\x00\x18ftypisom' + b'video-content'
                one=client.post('/api/agent/uploads',content=payload,headers=headers)
                two=client.post('/api/agent/uploads',content=payload,headers=headers)
                self.assertEqual(one.status_code,201)
                self.assertNotEqual(one.json()['video_path'],two.json()['video_path'])
                self.assertEqual((root/'input'/one.json()['video_path']).read_bytes(),payload)
                self.assertEqual(client.post('/api/agent/uploads',content=b'not video',headers=headers).status_code,415)
                self.assertEqual(client.post('/api/agent/uploads',content=payload,headers={**headers,'x-video-extension':'../bad.mp4'}).status_code,415)
                self.assertEqual(client.post('/api/agent/uploads',content=payload,headers={**headers,'content-length':str(1024**3+1)}).status_code,413)
                from unittest.mock import patch
                from collections import namedtuple
                usage = namedtuple('usage', 'total used free')(10, 9, 1)
                with patch('agent.api.shutil.disk_usage', return_value=usage):
                    self.assertEqual(client.post('/api/agent/uploads', content=payload, headers=headers).status_code,507)
                self.assertEqual(len(list((root/'input').iterdir())),2)


if __name__ == '__main__':
    unittest.main()
