"""
src/localization/file_ranker.py

Ranks repository files by relevance to a given issue.

Combines two signals:
  1. Keyword matching  — extract keywords from the issue text and score files
                         by how many keywords appear in their path, imports,
                         and symbol names.
  2. Structural score  — boost files that contain functions/classes explicitly
                         mentioned in error tracebacks or the issue body.

The result is a ranked list of files with their relevance scores, which
determines what code context is fed to the LLM for patch generation.
"""

import re
import os
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from src.localization.ast_analyzer import ASTAnalyzer, FileAnalysis
from src.utils.logging import setup_logger, log_step

logger = setup_logger()


@dataclass
class RankedFile:
    """A file ranked by relevance to the issue."""
    path: str
    score: float
    keyword_hits: List[str]
    symbol_hits: List[str]


class FileRanker:
    """
    Ranks files in a repository by relevance to a bug report.

    Strategy:
      1. Parse the issue text to extract:
         - File paths mentioned (e.g. "django/db/models/query.py")
         - Function/class names (e.g. "QuerySet.filter")
         - Error keywords (e.g. "TypeError", "AttributeError")
         - General technical terms

      2. Score each file by:
         - Direct path matches (highest weight)
         - Symbol name matches (function/class mentioned in issue)
         - Keyword matches in file content
         - Import proximity (files that import a mentioned module)

      3. Return top-N files sorted by score.
    """

    def __init__(
        self,
        keyword_weight: float = 0.4,
        structural_weight: float = 0.6,
        max_files: int = 50,
    ):
        self.keyword_weight = keyword_weight
        self.structural_weight = structural_weight
        self.max_files = max_files

    # ─────────────────────────────────────────────────────────────────────────
    #  Keyword extraction
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def extract_keywords(problem_statement: str) -> Dict[str, List[str]]:
        """
        Extract structured keywords from an issue's problem statement.

        Returns dict with:
          'file_paths'  : explicit file paths mentioned
          'symbols'     : function/class names (CamelCase or snake_case)
          'errors'      : exception class names
          'terms'       : general technical terms
        """
        keywords = {
            "file_paths": [],
            "symbols": [],
            "errors": [],
            "terms": [],
        }

        # ── File paths (e.g. "django/db/models/query.py") ───────────────────
        path_pattern = re.compile(
            r"[\w/\\]+\.(?:py|js|ts|java|go|rs|rb|cpp|c|h)",
            re.IGNORECASE,
        )
        for match in path_pattern.finditer(problem_statement):
            path = match.group(0).replace("\\", "/")
            keywords["file_paths"].append(path)

        # ── Python traceback file references ────────────────────────────────
        tb_pattern = re.compile(
            r'File\s+"([^"]+)",\s+line\s+(\d+)',
        )
        for match in tb_pattern.finditer(problem_statement):
            fpath = match.group(1)
            keywords["file_paths"].append(fpath)

        # ── Error/exception names ───────────────────────────────────────────
        error_pattern = re.compile(
            r"\b(\w*(?:Error|Exception|Warning|Fault))\b"
        )
        for match in error_pattern.finditer(problem_statement):
            keywords["errors"].append(match.group(1))

        # ── Function/class names (CamelCase or qualified names) ─────────────
        symbol_pattern = re.compile(
            r"\b([A-Z][a-zA-Z0-9]+(?:\.[a-z_][a-zA-Z0-9_]*)*)\b"
        )
        for match in symbol_pattern.finditer(problem_statement):
            sym = match.group(1)
            # Filter out common English words
            if len(sym) > 2 and sym not in ("The", "This", "That", "None", "True", "False"):
                keywords["symbols"].append(sym)

        # ── snake_case identifiers (likely function names) ──────────────────
        snake_pattern = re.compile(r"\b([a-z_][a-z0-9_]{2,})\b")
        for match in snake_pattern.finditer(problem_statement):
            term = match.group(1)
            if term not in ("the", "and", "for", "that", "this", "with", "from",
                            "but", "not", "are", "was", "were", "has", "have",
                            "been", "being", "does", "should", "would", "could",
                            "into", "when", "then", "than", "also", "just",
                            "some", "only", "other", "each", "every", "both"):
                keywords["terms"].append(term)

        # Deduplicate
        for key in keywords:
            keywords[key] = list(dict.fromkeys(keywords[key]))

        return keywords

    # ─────────────────────────────────────────────────────────────────────────
    #  File ranking
    # ─────────────────────────────────────────────────────────────────────────

    def rank_files(
        self,
        problem_statement: str,
        analyses: Dict[str, FileAnalysis],
        repo_path: str,
    ) -> List[RankedFile]:
        """
        Rank all analyzed files by relevance to the issue.

        Args:
            problem_statement : the issue text
            analyses          : file → FileAnalysis from ASTAnalyzer
            repo_path         : root path of the repository

        Returns:
            Sorted list of RankedFile (highest score first).
        """
        keywords = self.extract_keywords(problem_statement)
        ranked = []

        log_step(
            logger, "rank",
            f"Ranking {len(analyses)} files",
            paths=len(keywords["file_paths"]),
            symbols=len(keywords["symbols"]),
            errors=len(keywords["errors"]),
            terms=len(keywords["terms"]),
        )

        for rel_path, analysis in analyses.items():
            score = 0.0
            keyword_hits = []
            symbol_hits = []

            # ── Direct path match (very strong signal) ──────────────────────
            for kw_path in keywords["file_paths"]:
                # Normalise both paths for comparison
                norm_kw = kw_path.replace("\\", "/").lower()
                norm_rel = rel_path.replace("\\", "/").lower()

                if norm_kw in norm_rel or norm_rel.endswith(norm_kw):
                    score += 10.0
                    keyword_hits.append(f"path:{kw_path}")

            # ── Symbol name match ───────────────────────────────────────────
            file_symbol_names = {s.name.lower() for s in analysis.symbols}
            for sym in keywords["symbols"]:
                # Handle qualified names like "QuerySet.filter"
                parts = sym.split(".")
                for part in parts:
                    if part.lower() in file_symbol_names:
                        score += 5.0 * self.structural_weight
                        symbol_hits.append(part)

            # ── Error name in file ──────────────────────────────────────────
            source_lower = analysis.raw_source.lower()
            for error in keywords["errors"]:
                if error.lower() in source_lower:
                    score += 3.0 * self.structural_weight
                    keyword_hits.append(f"error:{error}")

            # ── General term matches in imports and source ──────────────────
            imports_text = " ".join(analysis.imports).lower()
            for term in keywords["terms"]:
                if term in imports_text:
                    score += 1.0 * self.keyword_weight
                    keyword_hits.append(f"import:{term}")
                elif term in source_lower:
                    score += 0.5 * self.keyword_weight
                    keyword_hits.append(f"content:{term}")

            # ── Boost test files slightly if issue mentions tests ───────────
            if "test" in rel_path.lower():
                if any("test" in t for t in keywords["terms"]):
                    score += 2.0

            if score > 0:
                ranked.append(RankedFile(
                    path=rel_path,
                    score=score,
                    keyword_hits=keyword_hits,
                    symbol_hits=symbol_hits,
                ))

        # Sort by score descending
        ranked.sort(key=lambda r: r.score, reverse=True)

        # Limit results
        ranked = ranked[:self.max_files]

        if ranked:
            log_step(
                logger, "rank",
                f"Top file: {ranked[0].path} (score={ranked[0].score:.1f})",
                total_ranked=len(ranked),
            )

        return ranked

    # ─────────────────────────────────────────────────────────────────────────
    #  Context building
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def build_code_context(
        ranked_files: List[RankedFile],
        analyses: Dict[str, FileAnalysis],
        max_files: int = 10,
        max_chars: int = 40000,
    ) -> str:
        """
        Build a code context string from the top-ranked files.

        Includes file paths, symbol signatures, and relevant source code.
        Respects a character budget to avoid overflowing the LLM context window.

        Returns:
            Formatted code context string ready for the LLM prompt.
        """
        context_parts = []
        total_chars = 0

        for ranked in ranked_files[:max_files]:
            analysis = analyses.get(ranked.path)
            if not analysis:
                continue

            # Build file section
            section = f"\n{'='*60}\n"
            section += f"File: {ranked.path} (relevance: {ranked.score:.1f})\n"
            section += f"{'='*60}\n"

            # Include full source if the file is short, otherwise just symbols
            if len(analysis.raw_source) < 3000:
                section += analysis.raw_source
            else:
                # Include only relevant symbols
                included_any = False
                for sym in analysis.symbols:
                    if (sym.name in ranked.symbol_hits or
                            any(sym.name.lower() in h.lower() for h in ranked.keyword_hits)):
                        section += f"\n# Lines {sym.start_line}-{sym.end_line}\n"
                        section += sym.body + "\n"
                        included_any = True

                # If no specific symbols matched, include the first 100 lines
                if not included_any:
                    lines = analysis.raw_source.split("\n")
                    section += "\n".join(lines[:100])
                    if len(lines) > 100:
                        section += f"\n# ... ({len(lines) - 100} more lines)\n"

            if total_chars + len(section) > max_chars:
                # Truncate this section to fit within budget
                remaining = max_chars - total_chars
                if remaining > 200:
                    section = section[:remaining] + "\n# ... (truncated)\n"
                else:
                    break

            context_parts.append(section)
            total_chars += len(section)

        return "\n".join(context_parts)
