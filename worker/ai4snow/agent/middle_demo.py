"""Explicitly requested real-LLM replay over existing CV outputs, isolated from service DB.

Usage: python -m agent.middle_demo --real-model --task-id <completed-task-id>
Never reconstructs missing historical model prompts; this is a new real invocation.
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver

from .config import CONFIG
from .graph import build_graph
from .harness import Harness, ToolRegistry, TraceRecorder
from .llm import DeepSeekLLM
from .middle_trace import write
from .store import AgentStore


class ExistingResultsOnly:
    """Demo-only guard. Production CV jobs and tool schemas are unchanged."""
    def submit(self, *_args, **_kwargs):
        raise ValueError('This isolated replay may only read existing CV results; new inference is disabled')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-model', action='store_true', help='Authorize an actual DeepSeek call')
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--session-id', help='Required for tasks owned by an existing session')
    parser.add_argument('--entry', choices=('normal', 'handoff'), default='normal')
    parser.add_argument('--question', default='这段视频下一次重点练什么？')
    args = parser.parse_args()
    if not args.real_model:
        parser.error('--real-model is required; no mock success will be generated')
    if not CONFIG.api_key:
        parser.error('DEEPSEEK_API_KEY is missing; configure it locally without pasting it into logs')
    with tempfile.TemporaryDirectory(prefix='ai4snow-middle-') as temporary:
        folder = Path(temporary)
        copied_db = folder / 'agent-copy.sqlite'
        with sqlite3.connect(f'{CONFIG.db_path.as_uri()}?mode=ro', uri=True) as source:
            with sqlite3.connect(copied_db) as destination:
                source.backup(destination)
        config = replace(CONFIG, db_path=copied_db, trace_path=folder/'trace.jsonl')
        store = AgentStore(copied_db)  # Only the copy receives startup recovery/migrations.
        job = store.get_job(args.task_id)
        if not job or job['state'] != 'completed':
            parser.error('A completed existing task is required')
        with store._connect() as db:
            owners = {r['session_id'] for r in db.execute(
                'SELECT session_id FROM analysis_requests WHERE task_id=?', (args.task_id,))}
        if owners and args.session_id not in owners:
            parser.error('Choose the task\'s actual owner with --session-id; cross-session replay is not allowed')
        session = args.session_id or 'middle-demo-' + uuid4().hex
        thread = 'middle-thread-' + uuid4().hex
        state = {'session_id': session, 'task_id': args.task_id, 'user_query': args.question}
        if args.entry == 'handoff':
            state['handoff_id'] = uuid4().hex  # New isolated replay request, not an old historical request.
        harness = Harness(ToolRegistry(store, ExistingResultsOnly()), TraceRecorder(config.trace_path),
                          max_steps=config.max_steps, max_tools=config.max_tool_calls, max_tokens=config.max_tokens)
        os.environ['MIDDLE_TEST_ENABLED'] = '1'
        os.environ['MIDDLE_TEST_PROVENANCE'] = 'live_deepseek_existing_cv_isolated_replay'
        clock = time.monotonic()
        with SqliteSaver.from_conn_string(str(folder/'checkpoints.sqlite')) as saver:
            graph = build_graph(config, DeepSeekLLM(config), ExistingResultsOnly(), harness, saver)
            result = graph.invoke(state, {'configurable': {'thread_id': thread}})
        summary = {'run_id': result.get('middle_run_id'), 'thread_id': thread, 'session_id': session,
                   'task_id': args.task_id, 'entry': args.entry, 'elapsed_s': time.monotonic()-clock,
                   'question': args.question, 'model': config.model, 'api': 'Responses API',
                   'tokens': result.get('token_usage'), 'tools': result.get('tool_count'),
                   'path': result.get('trace'), 'error': result.get('error'),
                   'validation': result.get('validation'), 'answer': result.get('answer'),
                   'isolation': 'SQLite backup, new thread and no new CV; no live service state written'}
        run_dir = config.root/'middle_test/runs'/result['middle_run_id']
        write(run_dir/'invocation_summary.json', summary)
        print('run_id:', result['middle_run_id'])
        print('export:', run_dir)
        print('tokens:', result.get('token_usage'), 'elapsed_s:', round(summary['elapsed_s'], 3))
        print('path:', ' -> '.join(e['event'] for e in result.get('trace', [])))
        print('runtime_validation:', result.get('validation', {}).get('passed'))
        print('answer:', result.get('answer'))


if __name__ == '__main__':
    main()
