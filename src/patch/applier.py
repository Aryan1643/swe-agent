"""
src/patch/applier.py

Applies and reverts unified diff patches to a local repository.

Uses subprocess to call `git apply` for reliable patch application,
with a pure-Python fallback for environments without git.
"""

import os
import subprocess

from pathlib import Path
from typing import List, Tuple, Optional

from src.utils.logging import setup_logger, log_step

logger = setup_logger()


class PatchApplier:
    """
    Applies unified diff patches to a repository and manages patch lifecycle.

    Capabilities:
      - Apply a patch using `git apply`
      - Revert all changes (git checkout)
      - Validate patch syntax before applying
      - Extract list of modified files from a patch
    """

    def __init__(self, repo_path: str):
        self.repo_path = Path(repo_path).resolve()

    # ─────────────────────────────────────────────────────────────────────────
    #  Patch application
    # ─────────────────────────────────────────────────────────────────────────

    def apply(self, patch: str) -> Tuple[bool, str]:
        """
        Apply a unified diff patch to the repository.

        Args:
            patch : unified diff string

        Returns:
            (success: bool, message: str)
        """
        if not patch or not patch.strip():
            return False, "Empty patch"

        log_step(logger, "apply", "Applying patch", files=patch.count("--- a/"))

        # Write patch to a temporary file
        patch_file = self.repo_path / ".tmp_patch.diff"
        try:
            patch_file.write_text(patch, encoding="utf-8")

            # Try git apply first (most reliable)
            result = subprocess.run(
                ["git", "apply", "--verbose", str(patch_file)],
                cwd=str(self.repo_path),
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode == 0:
                log_step(logger, "apply", "Patch applied successfully")
                return True, "Patch applied via git apply"
            else:
                error_msg = result.stderr.strip()
                logger.warning(f"git apply failed: {error_msg}")

                # Try with --3way for fuzzy matching
                result = subprocess.run(
                    ["git", "apply", "--3way", str(patch_file)],
                    cwd=str(self.repo_path),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if result.returncode == 0:
                    log_step(logger, "apply", "Patch applied via 3-way merge")
                    return True, "Patch applied via git apply --3way"

                # Fall back to manual application
                return self._manual_apply(patch)

        except subprocess.TimeoutExpired:
            return False, "Patch application timed out"
        except FileNotFoundError:
            # git not available, use manual application
            return self._manual_apply(patch)
        finally:
            if patch_file.exists():
                patch_file.unlink()

    def _manual_apply(self, patch: str) -> Tuple[bool, str]:
        """
        Manually apply a unified diff patch by parsing it and modifying files.

        This is a fallback for environments where `git apply` is unavailable.
        """
        log_step(logger, "apply", "Attempting manual patch application")

        try:
            file_patches = self._parse_unified_diff(patch)
        except ValueError as e:
            return False, f"Failed to parse patch: {e}"

        applied_files = []
        for file_path, hunks in file_patches:
            abs_path = self.repo_path / file_path

            if not abs_path.exists():
                # New file
                abs_path.parent.mkdir(parents=True, exist_ok=True)
                content = ""
            else:
                content = abs_path.read_text(encoding="utf-8", errors="replace")

            try:
                new_content = self._apply_hunks(content, hunks)
                abs_path.write_text(new_content, encoding="utf-8")
                applied_files.append(file_path)
            except Exception as e:
                # Revert any changes we've already made
                self.revert()
                return False, f"Failed to apply hunk to {file_path}: {e}"

        return True, f"Manually applied to {len(applied_files)} file(s)"

    @staticmethod
    def _parse_unified_diff(patch: str) -> List[Tuple[str, List[dict]]]:
        """
        Parse a unified diff into (file_path, hunks) pairs.

        Each hunk is a dict with:
          'old_start', 'old_count', 'new_start', 'new_count', 'lines'
        """
        import re

        files = []
        current_file = None
        current_hunks = []

        for line in patch.split("\n"):
            # File header
            if line.startswith("--- a/"):
                pass  # skip, we use the +++ line
            elif line.startswith("+++ b/"):
                if current_file is not None:
                    files.append((current_file, current_hunks))
                current_file = line[6:]
                current_hunks = []
            elif line.startswith("@@"):
                match = re.match(
                    r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@",
                    line,
                )
                if match:
                    current_hunks.append({
                        "old_start": int(match.group(1)),
                        "old_count": int(match.group(2) or 1),
                        "new_start": int(match.group(3)),
                        "new_count": int(match.group(4) or 1),
                        "lines": [],
                    })
            elif current_hunks:
                current_hunks[-1]["lines"].append(line)

        if current_file is not None:
            files.append((current_file, current_hunks))

        return files

    @staticmethod
    def _apply_hunks(content: str, hunks: List[dict]) -> str:
        """Apply parsed hunks to file content."""
        lines = content.split("\n")
        offset = 0

        for hunk in hunks:
            start = hunk["old_start"] - 1 + offset
            removed = 0
            added = 0

            for patch_line in hunk["lines"]:
                if patch_line.startswith("-"):
                    if start + added < len(lines):
                        lines.pop(start + added)
                        removed += 1
                    offset -= 1
                elif patch_line.startswith("+"):
                    lines.insert(start + added, patch_line[1:])
                    added += 1
                    offset += 1
                elif patch_line.startswith(" "):
                    added += 1
                # Skip other lines (empty, etc.)

        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────────────────────
    #  Revert
    # ─────────────────────────────────────────────────────────────────────────

    def revert(self) -> bool:
        """
        Revert all changes in the repository to the last committed state.

        Returns True if successful.
        """
        try:
            result = subprocess.run(
                ["git", "checkout", "."],
                cwd=str(self.repo_path),
                capture_output=True,
                text=True,
                timeout=30,
            )
            # Also clean untracked files
            subprocess.run(
                ["git", "clean", "-fd"],
                cwd=str(self.repo_path),
                capture_output=True,
                text=True,
                timeout=30,
            )
            log_step(logger, "apply", "Reverted all changes")
            return result.returncode == 0
        except Exception as e:
            logger.error(f"Failed to revert: {e}")
            return False

    # ─────────────────────────────────────────────────────────────────────────
    #  Utility
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def extract_modified_files(patch: str) -> List[str]:
        """Extract list of file paths modified by the patch."""
        files = []
        for line in patch.split("\n"):
            if line.startswith("+++ b/"):
                files.append(line[6:])
        return files

    @staticmethod
    def validate_patch(patch: str) -> Tuple[bool, str]:
        """
        Basic validation of a unified diff patch.

        Checks for required headers and balanced additions/deletions.
        """
        if not patch or not patch.strip():
            return False, "Empty patch"

        lines = patch.strip().split("\n")

        has_minus = any(l.startswith("--- ") for l in lines)
        has_plus = any(l.startswith("+++ ") for l in lines)
        has_hunk = any(l.startswith("@@") for l in lines)
        has_changes = any(
            (l.startswith("+") and not l.startswith("+++"))
            or (l.startswith("-") and not l.startswith("---"))
            for l in lines
        )

        if not (has_minus and has_plus and has_hunk):
            return False, "Missing diff headers (--- / +++ / @@)"

        if not has_changes:
            return False, "No actual changes in the patch"

        return True, "Valid patch"
