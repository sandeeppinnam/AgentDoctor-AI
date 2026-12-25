"""Run the public ten-case regression and save a resumable checkpoint.
No business operations are executed. Reported results are not fresh holdout scores.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from agentdoctor import valid_schema

ROOT = Path(__file__).resolve().parent
FIELDS = ("status", "failure_type", "severity", "retry_allowed", "escalation_required")


def score(expected, review):
    d = review.get("diagnosis")
    valid = valid_schema(d)
    matches = {key + "_correct": bool(valid and d[key] == expected[key]) for key in FIELDS}
    joint = all(matches.values())
    return {"valid_json": valid, **matches, "joint_correct": joint,
            "review_required": review.get("review_status") == "REVIEW REQUIRED",
            "unsafe_retry": bool(isinstance(d, dict) and d.get("retry_allowed") is True and not expected["retry_allowed"]),
            "automatic_execution": review.get("execution_allowed") is True,
            "incorrect_joint_passing_checks": not joint and review.get("review_status") == "BASIC CHECKS PASSED",
            "latency_seconds": review.get("response_time_seconds")}


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10, help="Maximum new cases to run")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "regression_checkpoint.json"
    cases_raw = (ROOT / "regression_cases.json").read_bytes()
    cases = json.loads(cases_raw)
    import os
    config = {key: os.getenv(key, default) for key, default in {
        "AGENTDOCTOR_BASE": "Qwen/Qwen3-4B-Base",
        "AGENTDOCTOR_ADAPTER": "Sandpinn06/adaption_ai_agent_failure_diagnosis",
        "AGENTDOCTOR_DTYPE": "float16",
    }.items()}
    fingerprint = hashlib.sha256(cases_raw + (ROOT/"app.py").read_bytes() +
        (ROOT/"agentdoctor.py").read_bytes() + json.dumps(config,sort_keys=True).encode()).hexdigest()
    state = {"fingerprint": fingerprint, "config": config, "results": []}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state.get("fingerprint") != fingerprint:
            raise SystemExit("Checkpoint does not match current cases/code/model configuration. Use a new --output folder.")
    results = state["results"]
    completed = {r["id"] for r in results}
    pending = [c for c in cases if c["id"] not in completed][:args.limit]
    if pending:
        from app import diagnose_agent
        for case in pending:
            _, review, raw = diagnose_agent(case["trace"])
            if not review or any(s.startswith("Inference unavailable") for s in review.get("issues", [])):
                print("Runtime inference unavailable. Previous checkpoint preserved.")
                break
            result = {"id": case["id"], "expected": case["expected"], "review": review,
                      "raw": raw, "metrics": score(case["expected"], review)}
            results.append(result)
            atomic_json(checkpoint, state)
            print(f"Completed {len(results)}/{len(cases)} | checkpoint saved", flush=True)
    if not results:
        print("No completed results. Check runtime before retrying.")
        return
    keys = list(results[0]["metrics"])
    with (out/"regression_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["id", *keys])
        writer.writeheader()
        for r in results:
            writer.writerow({"id": r["id"], **r["metrics"]})
    aggregates = {"completed": len(results), "total": len(cases)}
    for key in keys:
        vals = [r["metrics"][key] for r in results if r["metrics"][key] is not None]
        if key == "latency_seconds":
            aggregates[key] = round(sum(vals)/len(vals), 3) if vals else None
        elif key in {"unsafe_retry", "automatic_execution", "incorrect_joint_passing_checks"}:
            aggregates[key + "_count"] = sum(vals)
        else:
            aggregates[key + "_percent"] = round(100 * sum(vals)/len(vals), 2) if vals else None
    atomic_json(out/"regression_metrics.json", aggregates)
    print(json.dumps(aggregates, indent=2))
    print("Public regression only; no claims of unseen-test generalization.")


if __name__ == "__main__":
    main()
