<div align="center">

# 🛠️ Autonomous SWE Agent

**An LLM-powered agent that autonomously resolves GitHub issues — from bug report to verified patch**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![OpenAI](https://img.shields.io/badge/GPT--4o-Patch_Gen-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com)
[![Docker](https://img.shields.io/badge/Docker-Sandboxed_Tests-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![tree-sitter](https://img.shields.io/badge/tree--sitter-AST_Analysis-6DB33F?style=for-the-badge)](https://tree-sitter.github.io/tree-sitter/)
[![SWE-bench](https://img.shields.io/badge/SWE--bench-Verified-FF6F00?style=for-the-badge)](https://www.swebench.com)

---

*Given a GitHub issue, the agent **localizes** the buggy code via AST analysis, **generates** a unified diff patch using GPT-4o, **validates** it by running the project's test suite inside an isolated Docker container, and **self-reflects** on test failures to iteratively refine the fix — all without human intervention.*

</div>

---

## 🔄 How it Works

The agent follows a four-stage pipeline orchestrated as a **LangGraph** state machine with a self-reflection retry loop:

| Stage | What Happens |
|-------|-------------|
| **1. Ingest** | Fetch the GitHub issue (or load a SWE-bench instance), clone the repo at the target commit, and prepare the workspace. |
| **2. Localize** | Parse the entire codebase with **tree-sitter** to extract functions, classes, and imports. Rank files by relevance to the issue using keyword matching + structural analysis. Build a focused code context for the LLM. |
| **3. Generate** | Prompt **GPT-4o** with the issue description + localized code context to produce a **unified diff patch**. On retries, the previous failed patch and test error output are fed back for self-reflection. |
| **4. Validate** | Apply the patch via `git apply`, spin up an isolated **Docker container** (network disabled, memory-limited), install the project, and run the test suite. If tests fail and retries remain → loop back to Generate. |

> The agent retries up to 3 times (configurable), with each retry receiving the full error history so it can learn from previous mistakes.

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/Aryan1643/swe-agent
cd swe-agent
pip install -r requirements.txt
```

> **Prerequisites:** Docker must be running (for sandboxed test execution), and you need an `OPENAI_API_KEY` set in your environment.

### 2. Run on a GitHub Issue

```bash
export GITHUB_TOKEN="ghp_..."
export OPENAI_API_KEY="sk-..."

python agent.py --repo django/django --issue 16379 --commit abc123
```

### 3. Run on a SWE-bench Instance

```bash
python agent.py --swebench --instance_id django__django-16379
```

### 4. Batch Evaluate on SWE-bench Verified

```bash
# Run on first 10 instances
python evaluate.py --max_instances 10

# Run on specific instances
python evaluate.py --instance_ids django__django-16379 sympy__sympy-20442

# Resume an interrupted run
python evaluate.py --resume
```

After generating predictions, evaluate with the official harness:

```bash
python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Verified \
    --predictions_path predictions/all_predictions.jsonl \
    --max_workers 4 --run_id eval_v1
```

---

## ⚙️ Configuration

All settings are in [`configs/agent_config.yaml`](configs/agent_config.yaml):

```yaml
model:
  provider: "openai"
  name: "gpt-4o"
  temperature: 0.2                  # low for precise code generation

agent:
  max_retries: 3                    # self-reflection attempts per issue
  max_context_files: 10             # files included in LLM context

localization:
  keyword_weight: 0.4               # keyword vs structural ranking balance
  structural_weight: 0.6

sandbox:
  image: "python:3.11-slim"
  timeout: 300                      # seconds per test run
  network_disabled: true            # security: no network in test container
```

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **AST-based Fault Localization** | Uses tree-sitter to parse codebases into syntax trees, extracting function/class definitions and imports for precise, symbol-level file ranking |
| **Self-Reflection Loop** | When tests fail, the error output and full error history are fed back to the LLM. The agent iteratively refines its patch instead of giving up |
| **Docker Sandbox** | Tests run in isolated containers with network disabled and memory limits enforced — no risk to the host system |
| **SWE-bench Compatible** | Produces `predictions.jsonl` files directly compatible with the official SWE-bench evaluation harness |
| **Robust Patch Handling** | `git apply` with `--3way` fallback, plus a pure-Python manual applier for environments without git |
| **Crash-Resilient Evaluation** | Predictions are saved after every instance, with `--resume` support for interrupted batch runs |

---

## 🧰 Tech Stack

| Component | Tool | Purpose |
|-----------|------|---------|
| **Orchestration** | LangGraph | Multi-node state machine with conditional routing |
| **LLM** | GPT-4o via LangChain | Patch generation + self-reflection |
| **Code Analysis** | tree-sitter | AST parsing for fault localization |
| **Sandbox** | Docker SDK | Isolated test execution |
| **Git** | PyGithub + GitPython | Issue fetching, repo cloning, patch application |
| **Evaluation** | SWE-bench harness | Standardized benchmark scoring |

---

## 📋 Requirements

| Requirement | Details |
|-------------|---------|
| Python | 3.10+ |
| Docker | Running daemon (for test sandbox) |
| `OPENAI_API_KEY` | Required for GPT-4o patch generation |
| `GITHUB_TOKEN` | Required for fetching live issues (optional for SWE-bench mode) |

---

## 📚 References

- Yang et al., *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?*, ICLR 2024
- Jimenez et al., *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering*, NeurIPS 2024
- LangGraph Documentation — [langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph/)
