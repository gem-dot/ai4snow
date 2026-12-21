import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from .chunk import casi, jsba
from .manual import FILE, manual_chunks
from .index import DATA, INDEX, ROOT, digest, embed, load


def build(ref, html, output, lexical_only=False):
    items, sources = [], {}
    for lang, pattern in [('zh', 'CASI中文教材*.pdf'), ('en', 'CASI英文教材*.pdf')]:
        path, = ref.glob(pattern)
        sources[path.name] = digest(path)
        items.extend(casi(path, lang))
    sources[html.name] = digest(html)
    items.extend(jsba(html))
    manual = ref / FILE
    if manual.exists():
        sources[manual.name] = digest(manual)
        items.extend(manual_chunks(manual))
    elif output.exists() and FILE in load(output)['sources']:
        raise ValueError('Refusing to drop an indexed JSBA manual. Restore it in ref/ first.')
    rows = [chunk.record() for chunk in items]
    if len({c.id for c in items}) != len(rows):
        raise ValueError('duplicate IDs')
    pairs = [(c.lang, c.title + ' ' + c.text) for c in items if c.pdf_page is not None]
    binary = output.parent / 'embed'
    vectors = iter(embed(binary, pairs)) if not lexical_only else None
    for row in rows:
        row['kind'] = 'badge' if row['grade'] is not None else 'manual'
        row['vector'] = list(next(vectors)) if vectors and row['kind'] == 'manual' else []
    counts = Counter(c.lang for c in items)
    dense = sum(bool(r['vector']) for r in rows)
    if not counts['zh'] or not counts['en'] or (vectors and dense < len(pairs) * .95):
        raise ValueError('insufficient coverage, check the PDF and macOS language models')
    collections = Counter(r['system'] + '_' + r['kind'] for r in rows)
    meta = dict(schema=1, sources=sources, counts=counts, dense=dense, collections=collections,
                encoder=digest(binary) if vectors else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        candidate = Path(tmp) / 'index.json'
        candidate.write_text(json.dumps(dict(meta, chunks=rows), ensure_ascii=False), encoding='utf-8')
        load(candidate)
        os.replace(candidate, output)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ref', type=Path, default=ROOT / 'ref')
    parser.add_argument('--html', type=Path, default=DATA / 'jsba.html')
    parser.add_argument('--output', type=Path, default=INDEX)
    parser.add_argument('--lexical-only', action='store_true')
    args = parser.parse_args()
    build(args.ref, args.html, args.output, args.lexical_only)
