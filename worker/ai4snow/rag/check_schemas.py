"""Check V1 contracts against local files and in-process HTTP responses, offline."""
from collections import Counter
from pathlib import Path
import json
import subprocess
import sys

from .index import DATA, INDEX, ROOT, digest

SCHEMAS = Path(__file__).parent / 'schemas' / 'v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def capture():
    # Use the same isolated database and mock model as the Agent regression tests.
    from fastapi.testclient import TestClient
    from .api import app, Query
    sys.path.insert(0, str(ROOT / 'tests'))
    from test_teaching_rag import RealIndex
    from agent.teaching_rag import grounded

    sample = json.loads((SCHEMAS / 'examples/retrieve_request.json').read_text(encoding='utf-8'))
    queries = [
        ('CASI 落叶飘换方向总停', {}, 'bm25'),
        (sample.pop('query'), sample, 'bm25'),
        ('JSBA 二级短弯看什么', {}, 'badge'),
        ('JSBA 第24页', {}, 'page'),
        ('JSBA 教程第90页讲什么？', {}, 'page'),
        ('CASI 和 JSBA 用刃', {}, None),
        ('CASI 用刃', {'system': 'JSBA'}, 'conflict'),
        ('双板滑雪', {'discipline': 'alpine_ski'}, 'out_of_scope'),
        ('CASI 用刃', {'mode': 'hybrid'}, None),
    ]
    responses = []
    with TestClient(app) as client:
        health = client.get('/health')
        health.raise_for_status()
        for q, args, mode in queries:
            r = client.post('/retrieve', json=dict(query=q, **args))
            r.raise_for_status()
            body = r.json()
            require(not mode or body['mode'] == mode, q)
            responses.append(body)
        hit, = responses[1]['hits']
        require((hit['id'], hit['printed'], hit['pdf_page']) == ('jsba-manual-zh-24', 24, 11),
                'documented example changed')
        require(responses[4]['missing'] == ['JSBA'], 'missing page')
        require('+' in responses[5]['mode'], 'dual system')
        require(responses[8]['mode'] in ('hybrid', 'bm25_fallback'), 'hybrid path')
        require(client.post('/retrieve', json={'query':' '}).status_code == 422, 'blank query')
    answer = (SCHEMAS / 'examples/model_answer.json').read_text(encoding='utf-8')
    require(grounded(answer, responses[1]['hits'])[1], 'valid reference')
    require(not grounded(answer, responses[0]['hits'])[1], 'foreign reference')
    traces = []
    for i, expected in [(1, 'coach_model_response'), (4, 'rag_no_evidence')]:
        out, _ = RealIndex().chat(queries[i][0], answer)
        event, = (e for e in out['trace'] if e['event'] == expected)
        if i == 1:
            require([s['id'] for s in event['sources']] == json.loads(answer)['ids'], 'trace ids')
        traces.append(event)
    return dict(query=Query.model_json_schema(), health=health.json(), responses=responses, traces=traces)


def check():
    from jsonschema import Draft202012Validator as Validator
    from referencing import Registry, Resource

    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))

    schemas = {p.name.split('.')[0]: read(p) for p in SCHEMAS.glob('*.schema.json')}
    registry = Registry().with_resources((s['$id'], Resource.from_contents(s)) for s in schemas.values())
    validators = {}
    for name, schema in schemas.items():
        Validator.check_schema(schema)
        validators[name] = Validator(schema, registry=registry)

    def validate(name, obj):
        error = next(validators[name].iter_errors(obj), None)
        if error:
            raise ValueError(f'{name} {error.json_path}: {error.message[:180]}')

    examples = {p.stem: read(p) for p in (SCHEMAS / 'examples').glob('*.json')}
    require(schemas.keys() <= examples.keys(), 'missing example')
    for name, obj in examples.items():
        validate(name.split('.')[0], obj)
    bad = [
        ('retrieve_request', {'query': '  '}),
        ('retrieve_request', {'query': 'JSBA', 'k': 6}),
        ('retrieve_request', {'query': 'JSBA', 'extra': True}),
        ('chunk', examples['hit']),
        ('hit', examples['chunk']),
        ('hit', dict(examples['retrieve_response.badge']['hits'][0], printed=1)),
        ('retrieve_response', {'mode':'conflict', 'hits':[examples['hit']]}),
        ('health', dict(examples['health'], dense=1)),
        ('model_answer', {'answer':'回答', 'ids':['fake']}),
    ]
    for name, obj in bad:
        require(not validators[name].is_valid(obj), f'accepted invalid {name}')

    index = read(INDEX)
    validate('index', index)
    rows = index['chunks']
    require(len({r['id'] for r in rows}) == len(rows), 'duplicate id')
    counts = Counter(r['lang'] for r in rows)
    groups = Counter(r['system'] + '_' + r['kind'] for r in rows)
    require(counts == index['counts'] and groups == index['collections'], 'index counts')
    vectors = Counter((r['lang'], len(r['vector'])) for r in rows if r['vector'])
    require(sum(vectors.values()) == index['dense'], 'vector count')
    for name, sha in index['sources'].items():
        path = DATA / name if name == 'jsba.html' else ROOT / 'ref' / name
        require(path.name == name and digest(path) == sha, 'source hash mismatch')
    run = subprocess.run([ROOT / '.venv-agent/bin/python', '-m', 'rag.check_schemas', '--capture'],
                         cwd=ROOT, check=True, stdout=subprocess.PIPE)
    live = json.loads(run.stdout)
    query = live['query']
    query['properties']['query']['pattern'] = r'\S'
    require(query == {k:v for k,v in schemas['retrieve_request'].items() if not k.startswith('$')},
            'request schema drift')
    validate('health', live['health'])
    for key in ('counts','collections'):
        require(live['health'][key] == index[key], 'health vs index')
    for obj in live['responses']:
        validate('retrieve_response', obj)
    for event in live['traces']:
        validate('rag_trace', event)
    return dict(schemas=len(schemas), examples=len(examples), rejected=len(bad),
                chunks=len(rows), collections=groups, source_hashes=index['sources'],
                vectors={f'{lang}_{dim}':n for (lang,dim),n in vectors.items()},
                health=live['health'], modes=[r['mode'] for r in live['responses']],
                trace_events=[e['event'] for e in live['traces']])


if __name__ == '__main__':
    print(json.dumps(capture() if sys.argv[1:] == ['--capture'] else check(), ensure_ascii=False, indent=2))
