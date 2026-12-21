"""Atomic local index. No shared writable database, executable pickle or network."""
import hashlib
import json
import subprocess
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '.agent_runtime' / 'rag'
INDEX = DATA / 'index.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def embed(binary, pairs):
    data = ''.join(json.dumps(pair, ensure_ascii=False) + '\n' for pair in pairs)
    result = subprocess.run([binary], input=data, text=True, capture_output=True,
                            check=True, timeout=240 if len(pairs) > 2 else 3)
    vectors = [array('f', json.loads(line)) for line in result.stdout.splitlines()]
    if len(vectors) != len(pairs):
        raise ValueError('incomplete embedding response')
    return vectors


def load(path):
    doc = json.loads(path.read_text(encoding='utf-8'))
    if doc['schema'] != 1 or not doc['chunks']:
        raise ValueError('invalid index')
    for item in doc['chunks']:
        item['vector'] = array('f', item['vector'])
    return doc
