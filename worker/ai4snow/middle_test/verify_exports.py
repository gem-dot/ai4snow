"""Verify narrow, reproducible export invariants; NOT a semantic answer validator."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.middle_trace import write


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    root = ROOT/'middle_test'
    index = load(root/'run_index.json')
    report = {'scope': 'Export consistency only; no semantic, CV accuracy or coaching certification claim',
              'runs': [], 'index_unique': len({x['run_id'] for x in index}) == len(index)}
    for entry in index:
        rid = entry['run_id']
        paths = [root/part/rid for part in ('01_specialist','02_coach','03_validate','runs')]
        json_paths = [p for folder in paths for p in folder.glob('*.json')]
        parsed = [load(p) for p in json_paths]
        spec = load(paths[0]/'05_specialist_output.json')
        raw = load(paths[0]/'03_cv_raw_output.json')
        coach = load(paths[1]/'01_coach_input.json')
        validate = load(paths[2]/'01_validate_input.json')
        validation = load(paths[2]/'02_validate_output.json')
        final = load(paths[3]/'final_response.json')
        source = Path(raw['source']) if raw.get('source') else None
        csv_path = next((Path(a['path']) for a in raw['artifacts']
                         if a.get('path','').endswith('pressure_curve_timeseries.csv')), None)
        rows = {}
        if csv_path:
            with csv_path.open(encoding='utf-8', newline='') as f:
                rows = {int(r['frame']): r for r in csv.DictReader(f)}
        metrics = raw.get('metrics') or {}
        frame_bounds = bool(raw['events']) and all(
            metrics['analysis_window_start'] <= e['start_frame'] <= e['end_frame'] <= metrics['analysis_window_end']
            for e in raw['events'])
        timestamps = bool(rows) and bool(raw['events']) and all(
            math.isclose(float(rows[e[k+'_frame']]['time_sec']), e[k+'_sec'], abs_tol=1e-9)
            for e in raw['events'] for k in ('start','end'))
        matching_ids = all(all(d[k] == entry[k] for k in ('run_id','session_id','thread_id','analysis_task_id'))
                           for d in (spec, raw, coach, validate, validation, final))
        evidence = validate['actual_state'].get('tool_results', []) if validate.get('actual_state') else []
        checks = {
            'stage_id_links': matching_ids,
            'json_parse': len(parsed) == len(json_paths),
            'facts_have_matching_raw_task_value_source': spec['facts_match_raw_source'] is True,
            'coach_facts_match_or_explicitly_skipped': (coach['transport_facts_match_export_view'] is True
                                                       if coach['status'] == 'observed' else coach['status'] == 'not_executed'),
            'validate_received_actual_task_metrics': any(e.get('tool') == 'get_pressure_metrics'
                and e.get('result',{}).get('data',{}).get('job_id') == entry['analysis_task_id'] for e in evidence),
            'candidate_frames_in_analysis_window': frame_bounds,
            'candidate_timestamps_match_real_csv': timestamps,
            'artifact_exists_or_explicitly_missing': all(
                Path(a['path']).is_file() and Path(a['path']).stat().st_size == a['size_bytes']
                if a.get('exists_at_capture') else a.get('status') == 'missing' for a in raw['artifacts']),
            'raw_source_hash_unchanged': bool(source and source.is_file()
                                           and hashlib.sha256(source.read_bytes()).hexdigest() == raw['sha256']),
            'final_equals_actual_validate_output': final['answer'] == validation['actual_node_output']['answer'],
            'live_model_provenance_explicit': entry.get('model_adapter') == 'agent.llm.DeepSeekLLM'
                                            and entry['provenance'] == 'live_deepseek_existing_cv_isolated_replay',
        }
        report['runs'].append({'run_id': rid, 'json_files': len(json_paths), 'checks': checks,
                               'all_checked_invariants_passed': all(checks.values())})
    report['passed'] = report['index_unique'] and all(r['all_checked_invariants_passed'] for r in report['runs'])
    write(root/'validation_results.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
