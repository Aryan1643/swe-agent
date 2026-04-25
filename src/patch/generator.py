"""
src/patch/generator.py

LLM-based patch generation.

Given an issue description and localized code context, prompts the LLM
to produce a unified diff patch that fixes the bug.

Supports self-reflection: when a previous attempt fails, the error output
is fed back to the LLM alongside the original context.
"""

import re
from typing import Optional, List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.utils.logging import setup_logger, log_step

logger = setup_logger()


# ─────────────────────────────────────────────────────────────────────────────
#  Prompt templates
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert software engineer. Your task is to fix bugs in code repositories.

You will be given:
1. A problem statement (GitHub issue description)
2. Relevant code from the repository
3. Optionally, error output from a previous fix attempt

You MUST respond with ONLY a unified diff patch that fixes the issue.

Rules:
- Output ONLY the patch in unified diff format (starting with --- and +++)
- Do NOT include any explanation, commentary, or markdown formatting
- Do NOT wrap the patch in code blocks
- The patch must be minimal — change only what is necessary to fix the bug
- Preserve existing code style, indentation, and conventions
- Make sure the patch is syntactically valid and applies cleanly
- If fixing a multi-file bug, include all file changes in a single patch

Example output format:
--- a/path/to/file.py
+++ b/path/to/file.py
@@ -10,3 +10,4 @@
 existing_line()
-buggy_line()
+fixed_line()
+new_line()
 another_existing_line()
"""

FIRST_ATTEMPT_TEMPLATE = """## Problem Statement
{problem_statement}

## Relevant Code
{code_context}

{hints_section}

Generate a unified diff patch that fixes this issue. Output ONLY the patch."""

RETRY_TEMPLATE = """## Problem Statement
{problem_statement}

## Relevant Code
{code_context}

## Previous Attempt (Failed)
The following patch was attempted but did not fix the issue:

```diff
{previous_patch}
```

## Error Output
{error_output}

## Error History
{error_history}

Analyze the error output carefully. Generate a NEW unified diff patch that addresses the failure.
Do NOT repeat the same mistake. Output ONLY the patch."""


# ─────────────────────────────────────────────────────────────────────────────
#  Patch Generator
# ─────────────────────────────────────────────────────────────────────────────

class PatchGenerator:
    """
    Generates code patches using an LLM.

    Supports:
      - First-attempt generation from issue + code context
      - Retry generation with error feedback (self-reflection)
      - Multiple LLM providers (OpenAI, Anthropic via LangChain)
    """

    def __init__(
        self,
        model_name: str = "gpt-4o",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        provider: str = "openai",
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

        if provider == "openai":
            self.llm = ChatOpenAI(
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def generate(
        self,
        problem_statement: str,
        code_context: str,
        hints: str = "",
        previous_patch: Optional[str] = None,
        error_output: Optional[str] = None,
        error_history: Optional[List[str]] = None,
    ) -> str:
        """
        Generate a unified diff patch.

        Args:
            problem_statement : the GitHub issue text
            code_context      : relevant code snippets
            hints             : optional hints from issue comments
            previous_patch    : diff from the last failed attempt (for retries)
            error_output      : test error output from the last attempt
            error_history     : list of all previous error summaries

        Returns:
            Unified diff patch string.
        """
        is_retry = previous_patch is not None and error_output is not None

        if is_retry:
            log_step(logger, "generate", "Generating patch (retry with error feedback)")
            user_prompt = RETRY_TEMPLATE.format(
                problem_statement=problem_statement,
                code_context=code_context,
                previous_patch=previous_patch,
                error_output=self._truncate(error_output, 3000),
                error_history="\n".join(error_history or []),
            )
        else:
            log_step(logger, "generate", "Generating patch (first attempt)")
            hints_section = f"## Hints\n{hints}" if hints else ""
            user_prompt = FIRST_ATTEMPT_TEMPLATE.format(
                problem_statement=problem_statement,
                code_context=code_context,
                hints_section=hints_section,
            )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        response = self.llm.invoke(messages)
        raw_output = response.content

        # Clean and validate the patch
        patch = self._extract_patch(raw_output)

        if not patch:
            logger.warning("LLM did not produce a valid unified diff")
            return ""

        log_step(
            logger, "generate",
            "Patch generated",
            lines=len(patch.split("\n")),
            files=patch.count("--- a/"),
        )

        return patch

    # ─────────────────────────────────────────────────────────────────────────
    #  Patch extraction and cleaning
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_patch(raw_output: str) -> str:
        """
        Extract a clean unified diff from LLM output.

        Handles cases where the LLM wraps the patch in markdown code blocks
        or includes explanatory text.
        """
        # Remove markdown code blocks if present
        code_block_pattern = re.compile(
            r"```(?:diff|patch)?\s*\n(.*?)```",
            re.DOTALL,
        )
        match = code_block_pattern.search(raw_output)
        if match:
            raw_output = match.group(1)

        # Find the start of the unified diff
        lines = raw_output.strip().split("\n")
        patch_lines = []
        in_patch = False

        for line in lines:
            if line.startswith("--- ") or line.startswith("diff --git"):
                in_patch = True
            if in_patch:
                patch_lines.append(line)

        if not patch_lines:
            # Last resort: return the entire output if it looks like a diff
            if any(l.startswith("+") or l.startswith("-") for l in lines):
                return raw_output.strip()
            return ""

        return "\n".join(patch_lines)

    @staticmethod
    def _truncate(text: str, max_chars: int) -> str:
        """Truncate text to a maximum character count."""
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n... (truncated)"
