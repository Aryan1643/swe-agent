"""
src/graph/state.py

Shared typed state for the LangGraph multi-agent workflow.

Every node in the graph reads from and writes to this state.
The state flows through the pipeline:
    ingest → localize → generate → validate → (retry or finish)
"""

from typing import TypedDict, Annotated, Optional, List, Dict
import operator


class AgentState(TypedDict):
    """
    Shared state that persists across all LangGraph nodes.

    Fields are grouped by pipeline stage:
      - Issue context (set during ingestion)
      - Localization results (set during fault localization)
      - Patch data (set during generation)
      - Validation results (set during sandbox testing)
      - Control flow (managed by the orchestrator)
    """

    # ── Issue context ────────────────────────────────────────────────────────
    instance_id: str                       # SWE-bench instance ID or issue ref
    repo_name: str                         # e.g. "django/django"
    problem_statement: str                 # full issue title + body
    base_commit: str                       # commit SHA to checkout
    repo_path: str                         # local path to cloned repo
    hints: str                             # optional hints from issue comments

    # ── Test metadata (from SWE-bench) ───────────────────────────────────────
    fail_to_pass: List[str]                # tests that must flip to passing
    pass_to_pass: List[str]                # tests that must stay passing
    test_command: str                      # command to run tests

    # ── Localization results ─────────────────────────────────────────────────
    relevant_files: List[str]              # ranked list of relevant file paths
    code_context: str                      # extracted code snippets for LLM
    file_symbols: Dict[str, List[str]]     # file → list of function/class names

    # ── Patch data ───────────────────────────────────────────────────────────
    patch: str                             # current unified diff patch
    patched_files: List[str]               # list of files modified by the patch

    # ── Validation results ───────────────────────────────────────────────────
    test_exit_code: int                    # 0 = pass, non-zero = fail
    test_output: str                       # stdout + stderr from test run
    tests_passed: bool                     # whether all required tests passed

    # ── Control flow ─────────────────────────────────────────────────────────
    attempt: int                           # current retry attempt (starts at 1)
    max_retries: int                       # maximum allowed attempts
    error_history: Annotated[list, operator.add]  # append-mode: accumulates errors
    status: str                            # "running" | "success" | "failed"
    config: dict                           # full agent config dict
