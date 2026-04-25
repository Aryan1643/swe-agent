"""
agent.py — Main entry point for the Autonomous Software Engineering Agent.

Usage:
    # Run on a specific GitHub issue
    python agent.py --repo django/django --issue 16379 --commit abc123

    # Run on a SWE-bench instance
    python agent.py --swebench --instance_id django__django-16379

    # Run with custom config
    python agent.py --config configs/agent_config.yaml --repo django/django --issue 16379
"""

import os
import sys
import json
import argparse
import yaml
from pathlib import Path

from src.graph.workflow import build_workflow
from src.github.issue_client import GitHubClient
from src.utils.logging import setup_logger, log_step, Timer

logger = setup_logger()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Autonomous Software Engineering Agent"
    )

    # Mode
    parser.add_argument(
        "--swebench", action="store_true",
        help="Run on a SWE-bench dataset instance.",
    )

    # GitHub issue mode
    parser.add_argument("--repo", type=str, help="Repository (e.g. django/django)")
    parser.add_argument("--issue", type=int, help="Issue number")
    parser.add_argument("--commit", type=str, help="Base commit SHA to checkout")

    # SWE-bench mode
    parser.add_argument("--instance_id", type=str, help="SWE-bench instance ID")
    parser.add_argument(
        "--dataset", type=str,
        default="princeton-nlp/SWE-bench_Verified",
        help="HuggingFace dataset name",
    )

    # Config
    parser.add_argument(
        "--config", type=str,
        default="configs/agent_config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument("--max_retries", type=int, default=None)
    parser.add_argument("--output", type=str, default=None, help="Output patch file")

    return parser.parse_args()


def load_config(path: str) -> dict:
    """Load YAML config, returning empty dict if not found."""
    try:
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        logger.warning(f"Config not found: {path}")
        return {}


def run_on_github_issue(args, config: dict) -> dict:
    """
    Run the agent on a live GitHub issue.

    Returns the final agent state.
    """
    if not args.repo or not args.issue:
        print("Error: --repo and --issue required for GitHub issue mode.")
        sys.exit(1)

    agent_cfg = config.get("agent", {})
    workspace = agent_cfg.get("workspace_dir", "./workspace")

    # Fetch issue
    client = GitHubClient(workspace_dir=workspace)
    issue_data = client.fetch_issue(args.repo, args.issue)

    # Clone repo
    commit = args.commit or "HEAD"
    repo_path = client.clone_repo(args.repo, commit)

    # Build initial state
    initial_state = {
        "instance_id": f"{args.repo.replace('/', '__')}-{args.issue}",
        "repo_name": args.repo,
        "problem_statement": issue_data["problem_statement"],
        "base_commit": commit,
        "repo_path": repo_path,
        "hints": issue_data.get("comments", ""),
        "fail_to_pass": [],
        "pass_to_pass": [],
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
        "max_retries": args.max_retries or agent_cfg.get("max_retries", 3),
        "error_history": [],
        "status": "pending",
        "config": config,
    }

    return initial_state


def run_on_swebench(args, config: dict) -> dict:
    """
    Run the agent on a SWE-bench dataset instance.

    Returns the initial agent state.
    """
    from datasets import load_dataset

    log_step(logger, "swebench", f"Loading dataset: {args.dataset}")
    ds = load_dataset(args.dataset, split="test")

    # Find the target instance
    instance = None
    for row in ds:
        if row["instance_id"] == args.instance_id:
            instance = row
            break

    if instance is None:
        print(f"Error: instance_id '{args.instance_id}' not found in dataset.")
        sys.exit(1)

    agent_cfg = config.get("agent", {})
    workspace = agent_cfg.get("workspace_dir", "./workspace")

    client, issue_context = GitHubClient.from_swebench_instance(
        instance, workspace_dir=workspace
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
        "max_retries": args.max_retries or agent_cfg.get("max_retries", 3),
        "error_history": [],
        "status": "pending",
        "config": config,
    }

    return initial_state


def main():
    args = parse_args()
    config = load_config(args.config)

    print()
    print("=" * 60)
    print("  Autonomous Software Engineering Agent")
    print("=" * 60)
    print()

    # Build initial state based on mode
    if args.swebench:
        initial_state = run_on_swebench(args, config)
    else:
        initial_state = run_on_github_issue(args, config)

    # Build and run the workflow
    workflow = build_workflow()

    log_step(
        logger, "agent",
        f"Starting workflow for {initial_state['instance_id']}",
    )

    with Timer("total", logger):
        final_state = workflow.invoke(initial_state)

    # ── Output results ───────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  RESULTS")
    print("=" * 60)

    if final_state.get("tests_passed"):
        print(f"  Status:   ✅ SUCCESS")
    else:
        print(f"  Status:   ❌ FAILED")

    print(f"  Instance: {final_state['instance_id']}")
    print(f"  Attempts: {final_state.get('attempt', 0)}")
    print(f"  Files:    {final_state.get('patched_files', [])}")
    print()

    # Save patch
    patch = final_state.get("patch", "")
    if patch:
        output_path = args.output or f"outputs/{final_state['instance_id']}.patch"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        Path(output_path).write_text(patch, encoding="utf-8")
        print(f"  Patch saved to: {output_path}")

        # Also save as JSONL for SWE-bench evaluation
        if args.swebench:
            jsonl_path = f"predictions/{final_state['instance_id']}.jsonl"
            os.makedirs("predictions", exist_ok=True)
            prediction = {
                "instance_id": final_state["instance_id"],
                "model_name_or_path": "swe-agent-v1",
                "model_patch": patch,
            }
            with open(jsonl_path, "w") as f:
                f.write(json.dumps(prediction) + "\n")
            print(f"  Prediction saved to: {jsonl_path}")

    print()
    print("=" * 60)

    # Return exit code based on success
    return 0 if final_state.get("tests_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
