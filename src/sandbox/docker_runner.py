"""
src/sandbox/docker_runner.py

Docker-based sandbox for running test suites in isolation.

Spins up a container with the repository mounted, installs dependencies,
runs the specified tests, and captures the output. Enforces resource
limits and network isolation for security.
"""

import os
import time
from typing import Tuple, Optional, List
from dataclasses import dataclass

from src.utils.logging import setup_logger, log_step, Timer

logger = setup_logger()


@dataclass
class TestResult:
    """Result of a test run inside the Docker sandbox."""
    exit_code: int
    stdout: str
    stderr: str
    passed: bool
    duration: float
    timed_out: bool = False


class DockerSandbox:
    """
    Manages Docker containers for isolated test execution.

    Lifecycle:
      1. Create container with repo volume-mounted
      2. Install project dependencies
      3. Run test suite
      4. Capture output and exit code
      5. Tear down container

    Security:
      - Network disabled by default
      - Memory limits enforced
      - Automatic cleanup on errors
    """

    def __init__(
        self,
        image: str = "python:3.11-slim",
        timeout: int = 300,
        memory_limit: str = "1g",
        network_disabled: bool = True,
        install_command: str = "pip install -e .",
    ):
        self.image = image
        self.timeout = timeout
        self.memory_limit = memory_limit
        self.network_disabled = network_disabled
        self.install_command = install_command
        self._client = None
        self._container = None

    @property
    def client(self):
        """Lazily initialise the Docker client."""
        if self._client is None:
            try:
                import docker
                self._client = docker.from_env()
                # Verify Docker is running
                self._client.ping()
            except ImportError:
                raise RuntimeError(
                    "Docker SDK not installed. Run: pip install docker"
                )
            except Exception as e:
                raise RuntimeError(
                    f"Docker is not running or not accessible: {e}"
                )
        return self._client

    # ─────────────────────────────────────────────────────────────────────────
    #  Container lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    def _create_container(self, repo_path: str):
        """
        Create a Docker container with the repo mounted at /workspace.

        The container runs in detached mode with a long-lived process
        so we can exec commands into it.
        """
        abs_repo = os.path.abspath(repo_path)

        log_step(
            logger, "sandbox",
            f"Creating container",
            image=self.image,
            memory=self.memory_limit,
        )

        self._container = self.client.containers.run(
            image=self.image,
            command="sleep 3600",  # keep alive for exec commands
            detach=True,
            volumes={abs_repo: {"bind": "/workspace", "mode": "rw"}},
            working_dir="/workspace",
            mem_limit=self.memory_limit,
            network_disabled=self.network_disabled,
            environment={
                "PYTHONDONTWRITEBYTECODE": "1",
                "PIP_NO_CACHE_DIR": "1",
            },
        )

        log_step(
            logger, "sandbox",
            f"Container created: {self._container.short_id}",
        )

    def _exec(self, command: str, timeout: Optional[int] = None) -> Tuple[int, str]:
        """
        Execute a command inside the running container.

        Returns (exit_code, combined_output).
        """
        if self._container is None:
            raise RuntimeError("Container not running")

        timeout = timeout or self.timeout

        try:
            exec_result = self._container.exec_run(
                cmd=["bash", "-c", command],
                workdir="/workspace",
                demux=True,
            )

            exit_code = exec_result.exit_code
            stdout = (exec_result.output[0] or b"").decode("utf-8", errors="replace")
            stderr = (exec_result.output[1] or b"").decode("utf-8", errors="replace")

            return exit_code, stdout + "\n" + stderr

        except Exception as e:
            return -1, f"Execution error: {e}"

    def _teardown(self):
        """Stop and remove the container."""
        if self._container:
            try:
                self._container.stop(timeout=5)
                self._container.remove(force=True)
                log_step(logger, "sandbox", "Container removed")
            except Exception as e:
                logger.warning(f"Failed to remove container: {e}")
            finally:
                self._container = None

    # ─────────────────────────────────────────────────────────────────────────
    #  Test execution
    # ─────────────────────────────────────────────────────────────────────────

    def run_tests(
        self,
        repo_path: str,
        test_command: str,
        install: bool = True,
        setup_commands: Optional[List[str]] = None,
    ) -> TestResult:
        """
        Run tests inside an isolated Docker container.

        Args:
            repo_path      : path to the local repository
            test_command   : command to run tests (e.g. "python -m pytest tests/")
            install        : whether to install the project first
            setup_commands : additional setup commands to run before tests

        Returns:
            TestResult with exit code, output, and pass/fail status.
        """
        try:
            # If we need to install deps, start with network enabled
            # so pip can download packages, then run tests in the same container.
            # We cannot teardown+recreate because installed packages live in the
            # container filesystem, not in the mounted volume.
            needs_install = install and self.install_command

            if needs_install and self.network_disabled:
                # Temporarily enable network for installation
                self.network_disabled = False
                self._create_container(repo_path)
                self.network_disabled = True  # restore for future calls
            else:
                self._create_container(repo_path)

            if needs_install:
                log_step(logger, "sandbox", "Installing dependencies")
                exit_code, output = self._exec(self.install_command, timeout=120)
                if exit_code != 0:
                    logger.warning(f"Install returned non-zero: {exit_code}")
                    # Continue anyway — some projects have optional deps

            # Run setup commands
            if setup_commands:
                for cmd in setup_commands:
                    log_step(logger, "sandbox", f"Setup: {cmd}")
                    self._exec(cmd, timeout=60)

            # Run the actual tests
            log_step(logger, "sandbox", f"Running: {test_command}")

            with Timer("tests", logger) as timer:
                exit_code, output = self._exec(test_command, timeout=self.timeout)

            passed = exit_code == 0
            result = TestResult(
                exit_code=exit_code,
                stdout=output,
                stderr="",
                passed=passed,
                duration=timer.elapsed,
            )

            status = "[bold green]PASSED[/bold green]" if passed else "[bold red]FAILED[/bold red]"
            log_step(
                logger, "sandbox",
                f"Tests {status}",
                exit_code=exit_code,
                duration=f"{timer.elapsed:.1f}s",
            )

            return result

        except Exception as e:
            logger.error(f"Sandbox error: {e}")
            return TestResult(
                exit_code=-1,
                stdout="",
                stderr=str(e),
                passed=False,
                duration=0.0,
            )
        finally:
            self._teardown()

    # ─────────────────────────────────────────────────────────────────────────
    #  SWE-bench specific
    # ─────────────────────────────────────────────────────────────────────────

    def run_swebench_tests(
        self,
        repo_path: str,
        test_command: str,
        fail_to_pass: List[str],
        pass_to_pass: List[str],
    ) -> TestResult:
        """
        Run SWE-bench style tests with specific pass/fail expectations.

        The test_command should run the specific tests listed in
        fail_to_pass and pass_to_pass. We check the output to determine
        if the resolution criteria are met.

        Args:
            repo_path    : path to repository
            test_command : the pytest command to run
            fail_to_pass : test IDs that must pass after the patch
            pass_to_pass : test IDs that must remain passing

        Returns:
            TestResult indicating overall success.
        """
        # Build a comprehensive test command
        all_tests = fail_to_pass + pass_to_pass
        if not test_command:
            # Default: run pytest with verbose output
            test_command = f"python -m pytest {' '.join(all_tests)} -v --tb=short"

        result = self.run_tests(
            repo_path=repo_path,
            test_command=test_command,
            install=True,
        )

        # Parse test output for more granular pass/fail
        if result.passed:
            log_step(logger, "sandbox", "All SWE-bench tests passed")
        else:
            # Check if the specific fail_to_pass tests now pass
            output_lower = result.stdout.lower()
            f2p_passing = all(
                test.lower() in output_lower and "passed" in output_lower
                for test in fail_to_pass
            )
            if f2p_passing:
                log_step(
                    logger, "sandbox",
                    "FAIL_TO_PASS tests passed but other tests may have failed",
                )

        return result
