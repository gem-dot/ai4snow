"""Summarise JSONL harness traces after running comparable evaluation cases."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def summarize(trace_path: Path) -> dict:
    records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    calls = [item for item in records if item.get("event") == "tool_call"]
    validations = [item for item in records if item.get("event") == "validation"]
    return {
        "trace_records": len(records),
        "tool_call_success_rate": (sum(bool(item.get("ok")) for item in calls) / len(calls)) if calls else None,
        "invalid_tool_call_rate": (sum(not bool(item.get("ok")) for item in calls) / len(calls)) if calls else None,
        "evidence_validation_pass_rate": (sum(bool(item.get("passed")) for item in validations) / len(validations)) if validations else None,
        "error_categories": dict(Counter(item.get("error_type") for item in calls if item.get("error_type"))),
        "limitations": "Token, latency and completion-rate need a case manifest with externally timed executions; they are not invented from traces.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.trace), ensure_ascii=False, indent=2))
