"""
src/graph/workflow.py

LangGraph multi-agent workflow for autonomous bug fixing.

Defines the directed graph:
    ingest → localize → generate → validate → (retry or finish)

The self-reflection loop (validate → generate) enables the agent to
learn from failed attempts and refine its patches.
"""

from typing import Literal

from langgraph.graph import StateGraph, START, END

from src.graph.state import AgentState
from src.localization.ast_analyzer import ASTAnalyzer
from src.localization.file_ranker import FileRanker
from src.patch.generator import PatchGenerator
from src.patch.applier import PatchApplier
from src.sandbox.docker_runner import DockerSandbox
from src.github.issue_client import GitHubClient
from src.utils.logging import setup_logger, log_step, Timer

logger = setup_logger()


# ─────────────────────────────────────────────────────────────────────────────
#  Node functions
# ─────────────────────────────────────────────────────────────────────────────

def ingest_node(state: AgentState) -> dict:
    """
    INGEST: Validate inputs and prepare the workspace.

    Expects repo_path, problem_statement, and instance_id to already
    be set in the state (by the caller or from_swebench_instance).
    """
    log_step(
        logger, "ingest",
        f"Processing {state['instance_id']}",
        repo=state["repo_name"],
    )

    # Determine test command if not already set
    test_command = state.get("test_command", "")
    if not test_command:
        # Default to pytest for Python projects
        fail_to_pass = state.get("fail_to_pass", [])
        if fail_to_pass:
            test_command = f"python -m pytest {' '.join(fail_to_pass)} -xvs"
        else:
            test_command = "python -m pytest -x --tb=short"

    return {
        "test_command": test_command,
        "attempt": 1,
        "status": "running",
        "error_history": [],
    }


def localize_node(state: AgentState) -> dict:
    """
    LOCALIZE: Analyze the codebase and identify relevant files/symbols.

    Uses tree-sitter for AST analysis and keyword-based file ranking
    to determine which code to feed to the LLM.
    """
    log_step(logger, "localize", "Starting fault localization")

    with Timer("localization", logger):
        # Analyze the repository
        analyzer = ASTAnalyzer()
        analyses = analyzer.analyze_directory(state["repo_path"])

        # Rank files by relevance
        ranker = FileRanker()
        ranked = ranker.rank_files(
            problem_statement=state["problem_statement"],
            analyses=analyses,
            repo_path=state["repo_path"],
        )

        # Build code context for the LLM
        code_context = FileRanker.build_code_context(
            ranked_files=ranked,
            analyses=analyses,
            max_files=10,
            max_chars=40000,
        )

        # Get file → symbols map
        file_symbols = analyzer.get_file_symbols(analyses)

        # Get ranked file paths
        relevant_files = [r.path for r in ranked]

    log_step(
        logger, "localize",
        f"Found {len(relevant_files)} relevant files",
        context_chars=len(code_context),
    )

    return {
        "relevant_files": relevant_files,
        "code_context": code_context,
        "file_symbols": file_symbols,
    }


def generate_node(state: AgentState) -> dict:
    """
    GENERATE: Use the LLM to produce a unified diff patch.

    On first attempt, uses the issue + code context.
    On retry, also includes the previous error output for self-reflection.
    """
    attempt = state.get("attempt", 1)

    log_step(
        logger, "generate",
        f"Attempt {attempt}/{state.get('max_retries', 3)}",
    )

    # Read model config from state
    config = state.get("config", {})
    model_cfg = config.get("model", {})

    generator = PatchGenerator(
        model_name=model_cfg.get("name", "gpt-4o"),
        temperature=model_cfg.get("temperature", 0.2),
        max_tokens=model_cfg.get("max_tokens", 4096),
        provider=model_cfg.get("provider", "openai"),
    )

    # Determine if this is a retry
    is_retry = attempt > 1 and state.get("test_output")

    patch = generator.generate(
        problem_statement=state["problem_statement"],
        code_context=state["code_context"],
        hints=state.get("hints", ""),
        previous_patch=state.get("patch") if is_retry else None,
        error_output=state.get("test_output") if is_retry else None,
        error_history=state.get("error_history", []),
    )

    # Validate the patch structure
    valid, msg = PatchApplier.validate_patch(patch)
    if not valid:
        logger.warning(f"Invalid patch: {msg}")
        # Only set patch-related fields — test fields are validate_node's job
        return {
            "patch": "",
            "patched_files": [],
        }

    patched_files = PatchApplier.extract_modified_files(patch)

    return {
        "patch": patch,
        "patched_files": patched_files,
    }


def validate_node(state: AgentState) -> dict:
    """
    VALIDATE: Apply the patch and run tests in a Docker sandbox.

    If the patch is empty or invalid, marks the attempt as failed.
    """
    patch = state.get("patch", "")

    if not patch:
        return {
            "test_exit_code": -1,
            "test_output": "No patch to validate",
            "tests_passed": False,
            "error_history": [f"Attempt {state['attempt']}: No valid patch generated"],
        }

    log_step(logger, "validate", "Applying patch and running tests")

    # Apply the patch
    applier = PatchApplier(state["repo_path"])

    # First revert any previous changes
    applier.revert()

    success, msg = applier.apply(patch)
    if not success:
        log_step(logger, "validate", f"Patch application failed: {msg}")
        return {
            "test_exit_code": -1,
            "test_output": f"Patch application failed: {msg}",
            "tests_passed": False,
            "error_history": [f"Attempt {state['attempt']}: Patch apply failed — {msg}"],
        }

    # Read sandbox config from state
    config = state.get("config", {})
    sandbox_cfg = config.get("sandbox", {})

    sandbox = DockerSandbox(
        image=sandbox_cfg.get("image", "python:3.11-slim"),
        timeout=sandbox_cfg.get("timeout", 300),
        memory_limit=sandbox_cfg.get("memory_limit", "1g"),
        network_disabled=sandbox_cfg.get("network_disabled", True),
        install_command=sandbox_cfg.get("install_command", "pip install -e ."),
    )

    if state.get("fail_to_pass"):
        result = sandbox.run_swebench_tests(
            repo_path=state["repo_path"],
            test_command=state.get("test_command", ""),
            fail_to_pass=state.get("fail_to_pass", []),
            pass_to_pass=state.get("pass_to_pass", []),
        )
    else:
        result = sandbox.run_tests(
            repo_path=state["repo_path"],
            test_command=state["test_command"],
        )

    error_entry = ""
    if not result.passed:
        # Summarise the error for the history
        output_lines = result.stdout.split("\n")
        # Keep last 50 lines of output (usually contains the error)
        error_summary = "\n".join(output_lines[-50:])
        error_entry = f"Attempt {state['attempt']}: Tests failed (exit={result.exit_code})\n{error_summary[:500]}"

    return {
        "test_exit_code": result.exit_code,
        "test_output": result.stdout,
        "tests_passed": result.passed,
        "error_history": [error_entry] if error_entry else [],
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Routing logic
# ─────────────────────────────────────────────────────────────────────────────

def should_retry(state: AgentState) -> Literal["generate", "__end__"]:
    """
    Decide whether to retry patch generation or finish.

    Retry if:
      - Tests failed
      - We haven't exceeded max retries
      - The patch was at least partially valid

    Stop if:
      - Tests passed (success!)
      - Max retries exhausted
    """
    if state.get("tests_passed"):
        log_step(logger, "route", "[bold green]SUCCESS — tests passed![/bold green]")
        return "__end__"

    attempt = state.get("attempt", 1)
    max_retries = state.get("max_retries", 3)

    if attempt >= max_retries:
        log_step(
            logger, "route",
            f"[bold red]FAILED — max retries ({max_retries}) exhausted[/bold red]",
        )
        return "__end__"


    log_step(
        logger, "route",
        f"Retrying (attempt {attempt + 1}/{max_retries})",
    )

    return "generate"


def increment_attempt(state: AgentState) -> dict:
    """Increment the attempt counter before retrying."""
    return {"attempt": state.get("attempt", 1) + 1}


# ─────────────────────────────────────────────────────────────────────────────
#  Graph construction
# ─────────────────────────────────────────────────────────────────────────────

def build_workflow() -> StateGraph:
    """
    Construct the full LangGraph workflow.

    Graph structure:
        START → ingest → localize → generate → validate
                                        ↑           |
                                        |           ↓
                                   increment ← should_retry
                                                    |
                                                    ↓
                                                   END
    """
    builder = StateGraph(AgentState)

    # ── Add nodes ────────────────────────────────────────────────────────────
    builder.add_node("ingest", ingest_node)
    builder.add_node("localize", localize_node)
    builder.add_node("generate", generate_node)
    builder.add_node("validate", validate_node)
    builder.add_node("increment", increment_attempt)

    # ── Add edges ────────────────────────────────────────────────────────────
    # Linear flow: START → ingest → localize → generate → validate
    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "localize")
    builder.add_edge("localize", "generate")
    builder.add_edge("generate", "validate")

    # Self-reflection loop: validate → (retry or finish)
    builder.add_conditional_edges(
        "validate",
        should_retry,
        {
            "generate": "increment",  # retry: increment attempt first
            "__end__": END,            # done (success or max retries)
        },
    )

    # After incrementing, go back to generate
    builder.add_edge("increment", "generate")

    return builder.compile()
