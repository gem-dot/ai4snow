#!/usr/bin/env bash
# Run from any directory. Each execution writes its own local evidence folder.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv-agent/bin/python
mkdir -p .agent_runtime/rag_checks
out=$(mktemp -d .agent_runtime/rag_checks/run.XXXXXXXX)
echo "$out"
test -s .agent_runtime/rag/index.json
export AI4SNOW_RAG_SEARCH=bm25
for mode in off local; do
  AI4SNOW_RAG_MODE="$mode" "$py" -m unittest discover -s tests -v >"$out/$mode.log" 2>&1 || { tail -40 "$out/$mode.log"; exit 1; }
  tail -4 "$out/$mode.log"
done
"$py" -m rag.evaluate >"$out/quality.json"
"$py" -m rag.probe >"$out/probe.json"
if "$py" -c 'from rag.retrieve import local; raise SystemExit(not local().manual)'; then
  "$py" -m rag.manual_eval >"$out/manual.json"
fi
"$py" -m rag.smoke >"$out/http.log"
"$py" -m agent.phase4_eval >"$out/phase4.json"
"$py" -m agent.phase5_ablation >"$out/phase5.json"
"$py" - "$out" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
if (out/'manual.json').exists():
    for mode, report in json.loads((out/'manual.json').read_text()).items():
        print('JSBA manual', mode, 'top1', report['top1'], 'top3', report['top3'], '/', report['n'])
        if report['top3'] != report['n']:
            raise SystemExit('JSBA retrieval regression: ' + mode)
quality = json.loads((out/'quality.json').read_text())
for mode, report in quality.items():
    print(mode, report['total'], 'false matches', report['false_matches'],
          'dense queries', report['dense_queries'], 'median ms', report['median_ms'])
    if report['false_matches'] or report['total']['top3'] != report['total']['n']:
        raise SystemExit('Retrieval regression: ' + mode)
phase4 = json.loads((out/'phase4.json').read_text())
print('Phase 4', phase4['passed'], '/', phase4['case_count'])
if phase4['passed'] != phase4['case_count']:
    raise SystemExit('Phase 4 regression')
phase5 = json.loads((out/'phase5.json').read_text())
for r in phase5['results']:
    if r['guard_enabled']:
        print('Phase 5', r['mechanism'], r['task_success_rate'])
PY
