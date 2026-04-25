"""
evaluate.py — Batch evaluation on SWE-bench Verified.

Runs the agent on multiple SWE-bench instances and produces
a predictions.jsonl file compatible with the official evaluation harness.

Usage:
    # Run on full SWE-bench Verified
    python evaluate.py

    # Run on first N instances
    python evaluate.py --max_instances 10

    # Run on specific instances
    python evaluate.py --instance_ids django__django-16379 sympy__sympy-20442

    # Evaluate with official harness (after generating predictions)
    python -m swebench.harness.run_evaluation \\
        --dataset_name princeton-nlp/SWE-bench_Verified \\
        --predictions_path predictions/all_predictions.jsonl \\
        --max_workers 4 --run_id eval_v1
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path
from typing import List, Optional

from src.graph.workflow import build_workflow
from src.github.issue_client import GitHubClient
from src.utils.logging import setup_logger, log_step, Timer

logger = setup_logger()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the SWE agent on SWE-bench"
    )
    parser.add_argument(
        "--dataset", type=str,
        default="princeton-nlp/SWE-bench_Verified",
    )
    parser.add_argument(
        "--split", type=str, default="test",
    )
    parser.add_argument(
        "--max_instances", type=int, default=None,
        help="Max instances to evaluate (None = all).",
    )
    parser.add_argument(
        "--instance_ids", nargs="+", type=str, default=None,
        help="Specific instance IDs to evaluate.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="predictions",
    )
    parser.add_argument(
        "--max_retries", type=int, default=3,
    )
    parser.add_argument(
        "--config", type=str, default="configs/agent_config.yaml",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip instances that already have predictions.",
    )
    return parser.parse_args()


def evaluate():
    args = parse_args()

    # Load config
    import yaml
    try:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f) or {}
    except FileNotFoundError:
        config = {}

    print()
    print("=" * 60)
    print("  SWE-bench Evaluation")
    print("=" * 60)
    print()

    # Load dataset
    from datasets import load_dataset
    log_step(logger, "eval", f"Loading {args.dataset} ({args.split})")
    ds = load_dataset(args.dataset, split=args.split)
    log_step(logger, "eval", f"Loaded {len(ds)} instances")

    # Filter instances
    instances = list(ds)
    if args.instance_ids:
        instances = [i for i in instances if i["instance_id"] in args.instance_ids]
        log_step(logger, "eval", f"Filtered to {len(instances)} instances")
    if args.max_instances:
        instances = instances[:args.max_instances]
        log_step(logger, "eval", f"Limited to {args.max_instances} instances")

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Track results
    results = {
        "total": len(instances),
        "resolved": 0,
        "failed": 0,
        "errors": 0,
    }

    all_predictions = []

    # Check for existing predictions (resume mode)
    existing_ids = set()
    all_pred_path = output_dir / "all_predictions.jsonl"
    if args.resume and all_pred_path.exists():
        with open(all_pred_path, "r") as f:
            for line in f:
                pred = json.loads(line)
                existing_ids.add(pred["instance_id"])
                all_predictions.append(pred)
        log_step(logger, "eval", f"Resuming — {len(existing_ids)} already done")

    # Build workflow
    workflow = build_workflow()

    # Process each instance
    for idx, instance in enumerate(instances):
        instance_id = instance["instance_id"]

        if instance_id in existing_ids:
            log_step(logger, "eval", f"Skipping {instance_id} (already done)")
            continue

        print(f"\n{'─'*60}")
        print(f"  [{idx + 1}/{len(instances)}] {instance_id}")
        print(f"{'─'*60}")

        try:
            # Set up workspace
            client, issue_context = GitHubClient.from_swebench_instance(
                instance, workspace_dir="./workspace"
            )

            initial_state = {
                **issue_context,
                "test_command": "",
                "relevant_files": [],
                "code_context": "",
                "file_symbols": {},
                "patch": "",
                "patched_files": [],
                "test_exit_code": -1,
                "test_output": "",
                "tests_passed": False,
                "attempt": 0,
                "max_retries": args.max_retries,
                "error_history": [],
                "status": "pending",
                "config": config,
            }

            # Run the workflow
            with Timer(instance_id, logger):
                final_state = workflow.invoke(initial_state)

            patch = final_state.get("patch", "")
            passed = final_state.get("tests_passed", False)

            if passed:
                results["resolved"] += 1
                log_step(logger, "eval", f"✅ {instance_id} — RESOLVED")
            else:
                results["failed"] += 1
                log_step(logger, "eval", f"❌ {instance_id} — FAILED")

            # Save prediction
            prediction = {
                "instance_id": instance_id,
                "model_name_or_path": "swe-agent-v1",
                "model_patch": patch,
            }
            all_predictions.append(prediction)

            # Save individual prediction
            pred_file = output_dir / f"{instance_id}.jsonl"
            with open(pred_file, "w") as f:
                f.write(json.dumps(prediction) + "\n")

        except Exception as e:
            results["errors"] += 1
            logger.error(f"Error on {instance_id}: {e}")

            # Save empty prediction so evaluation doesn't skip
            prediction = {
                "instance_id": instance_id,
                "model_name_or_path": "swe-agent-v1",
                "model_patch": "",
            }
            all_predictions.append(prediction)

        # Write all predictions after each instance (for crash resilience)
        with open(all_pred_path, "w") as f:
            for pred in all_predictions:
                f.write(json.dumps(pred) + "\n")

    # ── Final report ─────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Total instances : {results['total']}")
    print(f"  Resolved        : {results['resolved']}")
    print(f"  Failed          : {results['failed']}")
    print(f"  Errors          : {results['errors']}")
    if results["total"] > 0:
        rate = results["resolved"] / results["total"]
        print(f"  Resolution rate : {rate:.2%}")
    print(f"\n  Predictions: {all_pred_path}")
    print()
    print("  To evaluate with the official harness:")
    print(f"  python -m swebench.harness.run_evaluation \\")
    print(f"      --dataset_name {args.dataset} \\")
    print(f"      --predictions_path {all_pred_path} \\")
    print(f"      --max_workers 4 --run_id eval_v1")
    print("=" * 60)


if __name__ == "__main__":
    evaluate()
