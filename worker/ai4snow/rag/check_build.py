"""Verify a new build against the installed corpus without overwriting it."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .build import build
from .index import DATA, INDEX, ROOT, load


def verify(dense):
    installed = load(INDEX)
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / 'index.json'
        if dense:
            shutil.copy2(DATA / 'embed', output.parent / 'embed')
        build(ROOT / 'ref', DATA / 'jsba.html', output, lexical_only=not dense)
        fresh = load(output)
        if fresh['sources'] != installed['sources'] or fresh['counts'] != installed['counts']:
            raise ValueError('source hashes or counts differ')
        for new, old in zip(fresh['chunks'], installed['chunks'], strict=True):
            vec, baseline = new.pop('vector'), old.pop('vector')
            if new != old:
                raise ValueError('chunk drift: ' + old['id'])
            if dense and (len(vec) != len(baseline) or
                          any(abs(x-y) > 1e-5 for x, y in zip(vec, baseline))):
                raise ValueError('embedding drift: ' + old['id'])
        # A bad HTML refresh must not replace the working index.
        before = output.read_bytes()
        invalid = Path(temp) / 'empty.html'
        invalid.write_text('<html></html>')
        try:
            build(ROOT / 'ref', invalid, output, lexical_only=True)
        except ValueError as exc:
            if 'badge table not found' not in str(exc):
                raise
        else:
            raise ValueError('invalid HTML accepted')
        if output.read_bytes() != before:
            raise ValueError('invalid HTML changed index')
        print(json.dumps(dict(matching_rows=len(fresh['chunks']), compared_vectors=fresh['dense'],
                              bad_refresh_preserved=True)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dense', action='store_true')
    verify(parser.parse_args().dense)
