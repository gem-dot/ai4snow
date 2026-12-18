"""Opt-in observable I/O snapshots. No hidden reasoning and no business decisions.

Export is local, synchronous and best effort. Re-export uses the frozen capture,
not a new model call or a new CV task. See middle_test/README.md for limitations.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from contextvars import ContextVar
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import uuid4

from langchain_core.runnables import RunnableConfig

CURRENT = ContextVar('ai4snow_middle_trace', default=None)
LOCK = RLock()
LOG = logging.getLogger(__name__)
SENSITIVE = re.compile(
    r'api.?key|authorization|cookie|secret|password|credential|'
    r'(?:access|refresh|auth|session)[_-]?token|^token$|email|phone|身份证', re.I)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    """Pattern-based privacy scrubbing, not a guarantee of arbitrary PII removal."""
    if isinstance(value, dict):
        return {str(k): '[REDACTED]' if SENSITIVE.search(str(k)) else clean(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, str):
        value = re.sub(r'(?i)(bearer\s+|sk-)[A-Za-z0-9_-]{12,}', '[REDACTED]', value)
        value = re.sub(r'''(?i)((?:["']?(?:api[_ -]?key|authorization|password|secret|cookie|access_token|token)["']?)\s*[:=]\s*["']?)[^"'\s,;{}]+''',
                       r'\1[REDACTED]', value)
        value = re.sub(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}', '[EMAIL]', value)
        return re.sub(r'(?<!\d)1[3-9]\d{9}(?!\d)', '[PHONE]', value)
    if isinstance(value, float) and not math.isfinite(value):
        return {'invalid_numeric': str(value)}
    if isinstance(value, bytes):
        return '[BINARY OMITTED]'
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return str(value)


def write(path, value):
    """UTF-8, mode 0600, atomic replacement of each file (not a multi-file txn)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False)
            if path.suffix == '.json' else clean(str(value)))
    fd, temporary = tempfile.mkstemp(prefix='.middle-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text + '\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def note(kind, data):
    ctx = CURRENT.get()
    if ctx:
        try:
            ctx[0].note(ctx[1], kind, ctx[2], data)
        except Exception as exc:
            # Never log payloads, credentials, or the exception message itself.
            LOG.warning('Middle capture skipped (%s)', type(exc).__name__)


class ObservedLLM:
    """Observe the adapter's public input/output; preserve its exact behavior."""
    def __init__(self, llm):
        self.llm = llm

    def complete(self, inputs, tools=None):
        started, clock = stamp(), time.monotonic()
        try:
            result = self.llm.complete(inputs, tools)
        except Exception as exc:
            note('model', {'inputs': inputs, 'tools': tools, 'started_at': started,
                           'finished_at': stamp(), 'duration_s': time.monotonic()-clock,
                           'status': 'error', 'error_type': type(exc).__name__})
            raise
        try:
            note('model', {'inputs': inputs, 'tools': tools, 'started_at': started,
                           'finished_at': stamp(), 'duration_s': time.monotonic()-clock,
                           'status': 'completed', 'result': asdict(result)})
        except Exception as exc:
            LOG.warning('Middle model capture skipped (%s)', type(exc).__name__)
        return result


class MiddleTrace:
    def __init__(self, config, harness=None, model_adapter=None):
        self.config, self.harness = config, harness
        self.model_adapter = model_adapter
        self.root = Path(config.root) / 'middle_test'
        self.runs = {}

    def note(self, run_id, kind, node, data):
        with LOCK:
            records = self.runs[run_id]['records']
            records.append(clean({'sequence': len(records)+1, 'kind': kind,
                                  'node': node, **data}))
            write(self.root / 'runs' / run_id / 'capture.json', self.runs[run_id])

    def wrap(self, name, function):
        def observed(state, config: RunnableConfig):
            run_id = state.get('middle_run_id') if name != 'route' else None
            if not run_id or run_id not in self.runs:
                run_id = uuid4().hex
                hashes = {}
                for filename in ('graph.py', 'agents.py', 'harness.py', 'evidence.py', 'motion_report.py'):
                    try:
                        hashes[filename] = hashlib.sha256((Path(__file__).parent / filename).read_bytes()).hexdigest()
                    except OSError:
                        hashes[filename] = None
                self.runs[run_id] = {
                    'run_id': run_id, 'session_id': state.get('session_id'),
                    'thread_id': config.get('configurable', {}).get('thread_id'),
                    'request_id': state.get('handoff_id'), 'created_at': stamp(),
                    'provenance': os.getenv('MIDDLE_TEST_PROVENANCE', 'observed_execution'),
                    'model': self.config.model,
                    'api': 'Responses API' if self.model_adapter == 'agent.llm.DeepSeekLLM' else 'not_used_by_this_adapter',
                    'model_adapter': self.model_adapter,
                    'model_parameters': {'reasoning': {'effort': 'none'},
                                         'timeout_s': self.config.llm_timeout_seconds,
                                         'max_retries': 0},
                    'source_sha256': hashes, 'records': []}
                self.runs[run_id]['registered_tools'] = list(self.harness.registry.tools) if self.harness else []
            token = CURRENT.set((self, run_id, name))
            started, clock = stamp(), time.monotonic()
            try:
                result = function(state)
            except Exception as exc:
                note('node', {'input': state, 'status': 'error',
                              'error_type': type(exc).__name__, 'started_at': started,
                              'finished_at': stamp(), 'duration_s': time.monotonic()-clock})
                self._safe_export(run_id)
                raise
            else:
                note('node', {'input': state, 'output': result, 'status': 'completed',
                              'started_at': started, 'finished_at': stamp(),
                              'duration_s': time.monotonic()-clock})
                if name in ('validate', 'comparison_context'):
                    self._safe_export(run_id)
            finally:
                CURRENT.reset(token)
            return {**result, 'middle_run_id': run_id}
        return observed

    def _safe_export(self, run_id):
        try:
            self.export(run_id)
        except Exception as exc:
            LOG.warning('Middle export skipped (%s)', type(exc).__name__)
        finally:
            self.runs.pop(run_id, None)

    def _sources(self, state):
        """Only inspect a task whose metrics were actually authorized and returned."""
        task_id = state.get('task_id')
        result = next((e['result']['data'] for e in state.get('tool_results', [])
                       if e.get('tool') == 'get_pressure_metrics' and e.get('result', {}).get('ok')
                       and e['result'].get('data', {}).get('job_id') == task_id), None)
        snapshot = {'task_id': task_id, 'origin': 'existing CV outputs; no new inference',
                    'metrics': None, 'artifacts': [], 'events': (result or {}).get('motion_events', [])}
        if result is None or self.harness is None:
            snapshot['unavailable_reason'] = 'No authorized successful metrics read in this execution'
            return snapshot
        job = self.harness.registry.store.get_job(task_id)
        snapshot['job'] = job
        if not job or not job.get('run_dir'):
            return snapshot
        folder = Path(job['run_dir']).resolve()
        if not folder.is_relative_to((self.config.root / 'output').resolve()):
            snapshot['unavailable_reason'] = 'Export source directory outside output/; raw tool response retained'
            return snapshot
        for path in sorted(folder.rglob('*')):
            if (path.is_file() and path.resolve().is_relative_to(folder)
                    and path.suffix.lower() in ('.json', '.csv', '.mp4', '.mov', '.png', '.jpg', '.pt', '.npz')):
                category = ('pose_overlay_video' if '_overlay' in path.name else
                            'pose_keypoints_cache' if 'rtmpose_keypoints' in path.name else
                            'tracking_boxes_cache' if 'bytetrack_boxes' in path.name else
                            'curve_analysis_video' if 'pressure_sync' in path.name else
                            'side_by_side_video' if 'side_by_side' in path.name else
                            'metrics' if path.name == 'pressure_curve_metrics.json' else
                            'event_timeseries' if path.suffix == '.csv' else 'other_pipeline_output')
                snapshot['artifacts'].append({
                    'task_id': task_id, 'path': str(path), 'exists_at_capture': True,
                    'size_bytes': path.stat().st_size, 'type': path.suffix.lower(), 'category': category,
                    'purpose': 'existing pipeline artifact; binary not copied'})
        metrics_file = folder / 'review' / 'pressure_curve_metrics.json'
        if metrics_file.is_file() and metrics_file.resolve().is_relative_to(folder):
            try:
                content = metrics_file.read_bytes()
                metrics = json.loads(content)
                if isinstance(metrics, dict):
                    snapshot.update(metrics=metrics, source=str(metrics_file),
                                    sha256=hashlib.sha256(content).hexdigest())
                else:
                    snapshot['error'] = 'Metrics JSON is not an object'
            except (ValueError, OSError):
                snapshot['error'] = 'Metrics JSON unreadable'
        if not any('keyframe' in a['path'] for a in snapshot['artifacts']):
            snapshot['artifacts'].append({'type': 'keyframes', 'exists_at_capture': False,
                'status': 'missing', 'reason': 'No keyframe found in this run directory; plots are not keyframes'})
        snapshot['captured_at'] = stamp()
        return snapshot

    def export(self, run_id):
        """Rebuild views from capture; never call an LLM, submit CV, or open a DB."""
        if not re.fullmatch(r'[a-f0-9]{32}', run_id):
            raise ValueError('Invalid middle run_id')
        base = self.root / 'runs' / run_id
        run = self.runs.get(run_id) or json.loads((base / 'capture.json').read_text(encoding='utf-8'))
        nodes = [r for r in run['records'] if r['kind'] == 'node']
        last = nodes[-1] if nodes else {}
        state = {**last.get('input', {}), **last.get('output', {})}
        initial = nodes[0].get('input', {}) if nodes else {}
        if 'source_snapshot' not in run:
            run['source_snapshot'] = clean(self._sources(state))
            write(base / 'capture.json', run)
        source = run['source_snapshot']
        models = [r for r in run['records'] if r['kind'] == 'model']
        tools = [r for r in run['records'] if r['kind'] == 'tool']
        tools = [{**r, 'call_index': i+1} for i, r in enumerate(tools)]
        transport = next((r for r in run['records'] if r['kind'] == 'coach_transport'), {})
        validation = state.get('validation', {})
        facts = transport.get('facts', validation.get('facts', []))
        events, artifacts = source['events'], source['artifacts']
        common = {k: run.get(k) for k in ('run_id', 'thread_id', 'session_id', 'request_id', 'provenance', 'model_adapter')}
        common['analysis_task_id'] = state.get('task_id')
        coach_models = [r for r in models if r['node'] == 'coach']
        specialist_models = [r for r in models if r['node'] == 'specialist']
        validate_node = next((r for r in nodes if r['node'] == 'validate'), {})
        coach_nodes = [r for r in nodes if r['node'] == 'coach']
        # These audits report narrow export consistency, NOT a new approval policy.
        raw = source.get('metrics') or {}
        checks = {key: 'unknown' for key in ('question_relevance', 'numeric_consistency',
                  'time_range_validity', 'evidence_grounding', 'artifact_availability', 'safety_boundaries')}
        if validation.get('numeric_claim_failures'):
            checks['numeric_consistency'] = 'fail'
        start, end = raw.get('analysis_window_start'), raw.get('analysis_window_end')
        if events and isinstance(start, int) and isinstance(end, int):
            checks['time_range_validity'] = ('pass' if all(
                start <= e.get('start_frame', -1) <= e.get('end_frame', -1) <= end
                for e in events) else 'fail')
        if artifacts:
            checks['artifact_availability'] = 'pass' if any(a.get('exists_at_capture') for a in artifacts) else 'fail'
        fact_sources_match = (all(f.get('source_task_id') == state.get('task_id') and
                                 raw.get(f['metric_name']) == f['metric_value'] and f.get('source')
                                 for f in facts) if facts and raw else None)
        transport_match = None
        if transport:
            try:
                transport_match = json.loads(transport['evidence_json']).get('facts') == facts
            except (ValueError, KeyError):
                transport_match = False
        spec = {**common, 'user_question': initial.get('user_query'),
                'specialist_status': 'observed' if specialist_models else 'not_executed',
                'analysis_summary': state.get('agent_outputs', {}).get(state.get('task_type'), ''),
                'actual_model_responses': [r.get('result') for r in specialist_models],
                'observations': facts, 'key_segments': events, 'training_implications': None,
                'limitations': ['Visual proxy, not plantar force or calibrated skiing ability',
                                'Specialist emits text/tool calls; Harness constructs Fact Records',
                                'Training implications are not a structured Specialist field'],
                'evidence_refs': [{'source': f['source'], 'task_id': f['source_task_id']} for f in facts],
                'facts_match_raw_source': fact_sources_match,
                'transport_to_coach': transport,
                'derivation': 'Export view of actual state, not a new Specialist reasoning step'}
        status = ('not_executed' if not validate_node else
                  'pass' if validation.get('passed') else 'fail')
        views = {
            '01_specialist': {
                '01_input.json': {**common, 'user_query': initial.get('user_query'),
                    'video_ref': source.get('job', {}).get('video_path'),
                    'intent': state.get('coach_intent'), 'intent_source': 'agent.agents.coach_intent / deterministic_route',
                    'initial_state': initial, 'actual_node_inputs': [r['input'] for r in nodes if r['node'] == 'specialist']},
                '02_tool_calls.json': {**common, 'calls': tools,
                    'not_called': [n for n in run.get('registered_tools', []) if n not in {t['tool'] for t in tools}],
                    'retry_note': 'No added retries. Repeated calls are recorded separately; model intent is unknown.'},
                '03_cv_raw_output.json': {**common, **source, 'actual_tool_results': state.get('tool_results', [])},
                '04_cv_artifacts.json': {**common, 'artifacts': artifacts,
                    'note': 'Availability is at capture time; no new binary files or keyframes generated'},
                '05_specialist_output.json': spec},
            '02_coach': {
                '01_coach_input.json': {**common, 'status': 'observed' if coach_models else 'not_executed',
                    'transport': transport, 'actual_model_inputs': [r['inputs'] for r in coach_models],
                    'specialist_ref': f'01_specialist/{run_id}/05_specialist_output.json',
                    'transport_facts_match_export_view': transport_match,
                    'mapping': 'Harness Fact Records → evidence_json.facts → Coach user prompt; agent_outputs[task_type] → specialist_note'},
                '02_coach_output.json': {**common, 'status': 'observed' if coach_nodes else 'not_executed',
                    'model_responses': [r.get('result') for r in coach_models],
                    'node_outputs': [r.get('output') for r in coach_nodes], 'model': run.get('model'),
                    'parameters': run.get('model_parameters')}},
            '03_validate': {
                '01_validate_input.json': {**common, 'status': 'observed' if validate_node else 'not_executed',
                    'actual_state': validate_node.get('input'), 'source_sha256': run.get('source_sha256'),
                    'rule_source': 'graph.validate / Harness.validate_evidence / evidence.numeric_claim_failures',
                    'specialist_ref': f'01_specialist/{run_id}/05_specialist_output.json'},
                '02_validate_output.json': {**common, 'status': status, 'checks': checks,
                    'actual_validation': validation, 'actual_node_output': validate_node.get('output'),
                    'approved_response': state.get('answer') if validate_node and validation.get('passed') else None,
                    'safe_failure_response': state.get('answer') if validate_node and not validation.get('passed') else None,
                    'note': 'Runtime pass is not a comprehensive semantic pass. Time check only covers CSV event frame bounds; artifact check only means at least one output exists. Unknown means not verified.'}}}
        for section, files in views.items():
            for filename, data in files.items():
                write(self.root / section / run_id / filename, data)
        tool_names = [t['tool'] for t in tools]
        explanations = {
            '01_specialist': ('specialist', f'收到问题：{initial.get("user_query")}；任务：{state.get("task_id")}。\n\n'
                f'实际工具：{tool_names}。模型的选择和参数见 02_tool_calls；不能推导未公开的思维过程。'
                f'原始指标见 03，文件引用见 04。Harness 依据 evidence.fact_records 的公式、有限值检查生成 {len(facts)} 条事实。'
                f'05 是此实际数据的导出视图，不是新增的模型结构化输出。来源一致性：{fact_sources_match}。'
                'Specialist 原回复仍保留；候选事件来自 CSV，不代表专业诊断。'),
            '02_coach': ('coach', f'实际模型调用数：{len(coach_models)}。输入只传事实、工具状态摘要、专业文本、必要历史和教学上下文；'
                '不把全部工具返回 JSON 无差别交给 Coach，但专业文本仍可能重复指标。'
                f'传输事实一致性：{transport_match}；实际 evidence_json 可能受现有 16000 字符裁剪。'
                '事实包只是观测视图，不是在运行时额外传输的文件。模型草稿见 02；未经支持的新陈述尚无完整语义验证，不能宣称全部可信。'),
            '03_validate': ('validate', f'实际是确定性函数，状态：{status}，不是独立 LLM Agent。\n\n'
                f'业务 validation：{json.dumps(validation, ensure_ascii=False)}\n\n'
                f'窄范围导出审计：{checks}。没有执行的检查保持 unknown。模型文本可能被规则完全替换；'
                '替换、失败说明与最终正文均据实际节点输出保存，没有新增修正循环。')}
        for section, (name, text) in explanations.items():
            write(self.root / section / run_id / f'{name}_explanation.md', f'# {name}\n\n{text}')
        refs = {section: [f'{section}/{run_id}/{name}' for name in files] for section, files in views.items()}
        linked_nodes = [{**r, 'input_ref': f'runs/{run_id}/capture.json#/records/{r["sequence"]-1}/input',
                         'output_ref': (f'runs/{run_id}/capture.json#/records/{r["sequence"]-1}/output'
                                        if 'output' in r else None)} for r in nodes]
        write(base / 'execution_trace.json', {**common, 'nodes': linked_nodes, 'records': run['records'],
              'stage_file_refs': refs, 'source_sha256': run.get('source_sha256'),
              'note': 'Sequence orders completed observations; started_at gives entry time. No hidden reasoning captured.'})
        write(base / 'final_response.json', {**common, 'status': status, 'actual_validation': validation,
              'answer': state.get('answer'), 'export_checks': checks,
              'model_call_count': len(models), 'model_tokens': sum(r.get('result', {}).get('total_tokens', 0) for r in models),
              'model_duration_s': sum(r.get('duration_s', 0) for r in models)})
        write(base / 'final_response.md', state.get('answer') or '未生成最终回复')
        path = ' → '.join(r['node'] for r in nodes)
        diagram = '\n'.join(f'  n{i}["{r["node"]}"]' + (f' --> n{i+1}' if i+1 < len(nodes) else '') for i, r in enumerate(nodes))
        write(base / 'end_to_end_report.md', f'# 真实执行追踪 {run_id}\n\n问题：{initial.get("user_query")}\n\n'
              f'来源：{run.get("provenance")}；任务：{state.get("task_id")}；线程：{run.get("thread_id")}。\n\n'
              f'实际路径：{path}。实际工具：{tool_names}。\n\n```mermaid\nflowchart LR\n{diagram}\n```\n\n'
              '没有重新计算 CV，也未复制视频。模型根据可见工具描述产生调用，工具经 Harness 验权后读取实际产物；'
              'Harness 将原指标转换为 Fact Records。Coach 如被执行，实际收到 evidence_json.facts 和专业文本；'
              '被跳过时明确 not_executed。Validate 为规则函数，可能完全替换模型草稿。'
              '本次不修复路由或校验能力。查看三个 explanation 文件了解字段映射和未验证事项。\n\n'
              f'事实来源一致：{fact_sources_match}；Coach 传输一致：{transport_match}；导出审计：{checks}。\n\n'
              '历史未保存的原始提示词和隐藏推理不能恢复；不能把输出视图冒充新的模型推理步骤。')
        with LOCK:
            index_file = self.root / 'run_index.json'
            index = json.loads(index_file.read_text(encoding='utf-8')) if index_file.exists() else []
            index = [item for item in index if item['run_id'] != run_id]
            index.append({**common, 'path': str(base), 'status': status, 'exported_at': stamp()})
            write(index_file, index)
        return base


def main():
    import argparse
    from .config import CONFIG
    parser = argparse.ArgumentParser(description='Re-export saved local I/O without model or CV execution')
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    print(MiddleTrace(CONFIG).export(args.run_id))


if __name__ == '__main__':
    main()
