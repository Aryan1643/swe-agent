"""
src/github/issue_client.py

GitHub API client for fetching issues and cloning repositories.

Uses PyGithub for REST API access and GitPython for local git operations.
Supports both live GitHub issues and SWE-bench dataset entries.
"""

import os
import shutil
from pathlib import Path
from typing import Optional, Dict, Tuple

from git import Repo
from github import Github, GithubException

from src.utils.logging import setup_logger, log_step

logger = setup_logger()


class GitHubClient:
    """
    Handles all GitHub and git interactions:
      - Fetching issue metadata (title, body, comments)
      - Cloning repositories at a specific commit
      - Generating diffs from local modifications
    """

    def __init__(self, token: Optional[str] = None, workspace_dir: str = "./workspace"):
        self.token = token or os.environ.get("GITHUB_TOKEN")
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        self._github = Github(self.token) if self.token else None

    # ─────────────────────────────────────────────────────────────────────────
    #  Issue fetching
    # ─────────────────────────────────────────────────────────────────────────

    def fetch_issue(self, repo_name: str, issue_number: int) -> Dict[str, str]:
        """
        Fetch a GitHub issue's title, body, and comments.

        Args:
            repo_name    : e.g. "django/django"
            issue_number : issue number

        Returns:
            dict with 'title', 'body', 'comments', 'problem_statement'
        """
        if not self._github:
            raise ValueError("GitHub token required. Set GITHUB_TOKEN env var.")

        log_step(logger, "github", f"Fetching issue #{issue_number} from {repo_name}")

        try:
            repo = self._github.get_repo(repo_name)
            issue = repo.get_issue(number=issue_number)
        except GithubException as e:
            raise RuntimeError(f"Failed to fetch issue: {e}") from e

        # Collect comments as hints
        comments = []
        for comment in issue.get_comments():
            comments.append(comment.body)

        problem_statement = f"{issue.title}\n\n{issue.body}"

        return {
            "title": issue.title,
            "body": issue.body or "",
            "comments": "\n---\n".join(comments),
            "problem_statement": problem_statement,
        }

    # ─────────────────────────────────────────────────────────────────────────
    #  Repository cloning
    # ─────────────────────────────────────────────────────────────────────────

    def clone_repo(
        self,
        repo_name: str,
        base_commit: str,
        clone_depth: int = 0,
    ) -> str:
        """
        Clone a repository and reset to a specific commit.

        Args:
            repo_name   : e.g. "django/django"
            base_commit : SHA to reset to
            clone_depth : 0 for full clone, >0 for shallow

        Returns:
            Absolute path to the cloned repo directory.
        """
        # Sanitise repo name for directory
        dir_name = repo_name.replace("/", "__")
        repo_path = self.workspace_dir / dir_name

        # Clean up existing clone
        if repo_path.exists():
            log_step(logger, "github", f"Removing existing clone at {repo_path}")
            shutil.rmtree(repo_path, ignore_errors=True)

        # Build clone URL
        if self.token:
            clone_url = f"https://x-access-token:{self.token}@github.com/{repo_name}.git"
        else:
            clone_url = f"https://github.com/{repo_name}.git"

        log_step(
            logger, "github",
            f"Cloning {repo_name}",
            commit=base_commit[:8],
        )

        # Clone
        clone_kwargs = {}
        if clone_depth > 0:
            clone_kwargs["depth"] = clone_depth

        try:
            local_repo = Repo.clone_from(clone_url, str(repo_path), **clone_kwargs)
        except Exception as e:
            raise RuntimeError(f"Failed to clone {repo_name}: {e}") from e

        # If shallow clone, we need to fetch the specific commit
        if clone_depth > 0:
            try:
                local_repo.git.fetch("origin", base_commit)
            except Exception:
                # Fall back to full fetch if the commit isn't reachable
                local_repo.git.fetch("--unshallow")

        # Reset to the target commit
        try:
            local_repo.git.checkout(base_commit, force=True)
        except Exception as e:
            raise RuntimeError(
                f"Failed to checkout {base_commit[:8]} in {repo_name}: {e}"
            ) from e

        abs_path = str(repo_path.resolve())
        log_step(logger, "github", f"Repo ready at {abs_path}")
        return abs_path

    # ─────────────────────────────────────────────────────────────────────────
    #  Diff extraction
    # ─────────────────────────────────────────────────────────────────────────

    def extract_diff(self, repo_path: str) -> str:
        """
        Extract a unified diff of all unstaged changes in the repo.

        This captures the patch that the agent has applied, in the exact
        format expected by SWE-bench evaluation (unified diff).

        Returns:
            Unified diff string.
        """
        repo = Repo(repo_path)
        diff = repo.git.diff()
        return diff

    def get_changed_files(self, repo_path: str) -> list:
        """
        List files modified in the working tree (unstaged changes).

        Returns:
            List of relative file paths.
        """
        repo = Repo(repo_path)
        changed = [item.a_path for item in repo.index.diff(None)]
        untracked = repo.untracked_files
        return changed + untracked

    # ─────────────────────────────────────────────────────────────────────────
    #  SWE-bench integration
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def from_swebench_instance(instance: dict, workspace_dir: str = "./workspace") -> Tuple["GitHubClient", Dict]:
        """
        Construct a GitHubClient and issue context from a SWE-bench dataset entry.

        Args:
            instance     : a single row from the SWE-bench dataset
            workspace_dir: where to clone

        Returns:
            (client, issue_context) where issue_context contains all fields
            needed to populate AgentState.
        """
        client = GitHubClient(workspace_dir=workspace_dir)

        repo_name = instance["repo"]
        base_commit = instance["base_commit"]
        repo_path = client.clone_repo(repo_name, base_commit)

        # Parse test lists (stored as JSON strings in SWE-bench)
        import json
        fail_to_pass = json.loads(instance.get("FAIL_TO_PASS", "[]"))
        pass_to_pass = json.loads(instance.get("PASS_TO_PASS", "[]"))

        issue_context = {
            "instance_id": instance["instance_id"],
            "repo_name": repo_name,
            "problem_statement": instance["problem_statement"],
            "base_commit": base_commit,
            "repo_path": repo_path,
            "hints": instance.get("hints_text", ""),
            "fail_to_pass": fail_to_pass,
            "pass_to_pass": pass_to_pass,
        }

        return client, issue_context
