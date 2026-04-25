"""
src/localization/ast_analyzer.py

AST-based code analysis using tree-sitter.

Parses source files into syntax trees and extracts structural information:
  - Function definitions (name, line range, body)
  - Class definitions (name, line range, methods)
  - Import statements
  - Top-level variable assignments

This structural understanding enables precise fault localization —
instead of dumping entire files into the LLM context, we extract
only the relevant code symbols.
"""

import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from src.utils.logging import setup_logger, log_step

logger = setup_logger()


# ─────────────────────────────────────────────────────────────────────────────
#  Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CodeSymbol:
    """A parsed code symbol (function, class, or import)."""
    name: str
    kind: str              # "function" | "class" | "method" | "import"
    file_path: str
    start_line: int
    end_line: int
    body: str              # the full source text of this symbol
    parent: Optional[str] = None  # parent class name for methods


@dataclass
class FileAnalysis:
    """Complete analysis of a single source file."""
    file_path: str
    symbols: List[CodeSymbol] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    raw_source: str = ""


# ─────────────────────────────────────────────────────────────────────────────
#  Language support
# ─────────────────────────────────────────────────────────────────────────────

# Queries for extracting symbols from Python files
_PYTHON_QUERIES = {
    "functions": """
        (function_definition
            name: (identifier) @func.name
        ) @func.def
    """,
    "classes": """
        (class_definition
            name: (identifier) @class.name
            body: (block) @class.body
        ) @class.def
    """,
    "imports": """
        [
            (import_statement) @import
            (import_from_statement) @import
        ]
    """,
}


def _get_parser_and_language(extension: str):
    """
    Lazily load the tree-sitter parser and language for a given file extension.

    Returns (parser, language) or (None, None) if the extension is unsupported.
    """
    try:
        from tree_sitter import Parser, Language

        if extension == ".py":
            import tree_sitter_python as ts_python
            lang = Language(ts_python.language())
        else:
            # Extend here for .js, .ts, .java, etc.
            return None, None

        parser = Parser(lang)
        return parser, lang

    except ImportError:
        logger.warning(
            "tree-sitter not installed. "
            "Install with: pip install tree-sitter tree-sitter-python"
        )
        return None, None


# ─────────────────────────────────────────────────────────────────────────────
#  AST Analyzer
# ─────────────────────────────────────────────────────────────────────────────

class ASTAnalyzer:
    """
    Analyzes source files using tree-sitter to extract structural information.

    Capabilities:
      - Parse individual files into symbol tables
      - Parse entire directories recursively
      - Extract specific functions/classes by name
      - Build import dependency graphs
    """

    def __init__(self, supported_extensions: Optional[List[str]] = None):
        self.supported_extensions = supported_extensions or [".py"]
        self._parsers = {}  # extension → (parser, language)
        self._analyses = {}  # file_path → FileAnalysis

    def _get_parser(self, extension: str):
        """Get or create a parser for the given extension."""
        if extension not in self._parsers:
            self._parsers[extension] = _get_parser_and_language(extension)
        return self._parsers[extension]

    # ─────────────────────────────────────────────────────────────────────────
    #  File-level analysis
    # ─────────────────────────────────────────────────────────────────────────

    def analyze_file(self, file_path: str) -> Optional[FileAnalysis]:
        """
        Parse a single file and extract all code symbols.

        Returns FileAnalysis or None if the file cannot be parsed.
        """
        path = Path(file_path)
        extension = path.suffix

        if extension not in self.supported_extensions:
            return None

        parser, language = self._get_parser(extension)
        if parser is None:
            return self._fallback_analyze(file_path)

        try:
            source = path.read_bytes()
            source_text = source.decode("utf-8", errors="replace")
        except (IOError, OSError) as e:
            logger.warning(f"Cannot read {file_path}: {e}")
            return None

        tree = parser.parse(source)
        analysis = FileAnalysis(file_path=file_path, raw_source=source_text)

        # Extract functions (including methods)
        if extension == ".py":
            self._extract_python_symbols(tree, language, source_text, analysis)

        self._analyses[file_path] = analysis
        return analysis

    def _extract_python_symbols(
        self, tree, language, source_text: str, analysis: FileAnalysis
    ):
        """Extract functions, classes, and imports from a Python AST."""
        lines = source_text.split("\n")

        # ── Functions ────────────────────────────────────────────────────────
        func_query = language.query(_PYTHON_QUERIES["functions"])
        func_captures = func_query.captures(tree.root_node)

        for node, capture_name in func_captures:
            if capture_name == "func.def":
                name_node = None
                for child in node.children:
                    if child.type == "identifier":
                        name_node = child
                        break

                if name_node is None:
                    continue

                func_name = name_node.text.decode("utf-8")
                start_line = node.start_point[0] + 1
                end_line = node.end_point[0] + 1
                body = "\n".join(lines[start_line - 1 : end_line])

                # Check if this is a method (parent is a class body)
                parent_class = None
                parent = node.parent
                while parent:
                    if parent.type == "class_definition":
                        for child in parent.children:
                            if child.type == "identifier":
                                parent_class = child.text.decode("utf-8")
                                break
                        break
                    parent = parent.parent

                symbol = CodeSymbol(
                    name=func_name,
                    kind="method" if parent_class else "function",
                    file_path=analysis.file_path,
                    start_line=start_line,
                    end_line=end_line,
                    body=body,
                    parent=parent_class,
                )
                analysis.symbols.append(symbol)

        # ── Classes ──────────────────────────────────────────────────────────
        class_query = language.query(_PYTHON_QUERIES["classes"])
        class_captures = class_query.captures(tree.root_node)

        for node, capture_name in class_captures:
            if capture_name == "class.def":
                name_node = None
                for child in node.children:
                    if child.type == "identifier":
                        name_node = child
                        break

                if name_node is None:
                    continue

                class_name = name_node.text.decode("utf-8")
                start_line = node.start_point[0] + 1
                end_line = node.end_point[0] + 1
                body = "\n".join(lines[start_line - 1 : end_line])

                symbol = CodeSymbol(
                    name=class_name,
                    kind="class",
                    file_path=analysis.file_path,
                    start_line=start_line,
                    end_line=end_line,
                    body=body,
                )
                analysis.symbols.append(symbol)

        # ── Imports ──────────────────────────────────────────────────────────
        import_query = language.query(_PYTHON_QUERIES["imports"])
        import_captures = import_query.captures(tree.root_node)

        for node, capture_name in import_captures:
            if capture_name == "import":
                import_text = node.text.decode("utf-8").strip()
                analysis.imports.append(import_text)

    def _fallback_analyze(self, file_path: str) -> Optional[FileAnalysis]:
        """
        Regex-based fallback when tree-sitter is unavailable.
        Less accurate but functional.
        """
        import re

        try:
            source = Path(file_path).read_text(encoding="utf-8", errors="replace")
        except (IOError, OSError):
            return None

        analysis = FileAnalysis(file_path=file_path, raw_source=source)
        lines = source.split("\n")

        # Simple regex patterns for Python
        func_pattern = re.compile(r"^(\s*)def\s+(\w+)\s*\(", re.MULTILINE)
        class_pattern = re.compile(r"^(\s*)class\s+(\w+)\s*[:\(]", re.MULTILINE)
        import_pattern = re.compile(
            r"^(?:from\s+\S+\s+)?import\s+.+", re.MULTILINE
        )

        for match in func_pattern.finditer(source):
            indent = len(match.group(1))
            name = match.group(2)
            start_line = source[:match.start()].count("\n") + 1
            # Estimate end line by finding next definition at same or lower indent
            end_line = start_line
            for i in range(start_line, len(lines)):
                line = lines[i]
                if i > start_line and line.strip() and not line.startswith(" " * (indent + 1)):
                    if line.strip().startswith(("def ", "class ")):
                        break
                end_line = i + 1

            body = "\n".join(lines[start_line - 1 : end_line])
            analysis.symbols.append(CodeSymbol(
                name=name,
                kind="function" if indent == 0 else "method",
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                body=body,
            ))

        for match in import_pattern.finditer(source):
            analysis.imports.append(match.group(0).strip())

        self._analyses[file_path] = analysis
        return analysis

    # ─────────────────────────────────────────────────────────────────────────
    #  Directory-level analysis
    # ─────────────────────────────────────────────────────────────────────────

    def analyze_directory(self, dir_path: str, max_files: int = 500) -> Dict[str, FileAnalysis]:
        """
        Recursively analyze all supported files in a directory.

        Args:
            dir_path  : root directory to scan
            max_files : safety limit to prevent scanning massive repos

        Returns:
            dict mapping file paths to their FileAnalysis objects
        """
        results = {}
        count = 0

        for root, dirs, files in os.walk(dir_path):
            # Skip hidden dirs, __pycache__, node_modules, .git, etc.
            dirs[:] = [
                d for d in dirs
                if not d.startswith(".")
                and d not in ("__pycache__", "node_modules", ".git", "venv", ".venv")
            ]

            for fname in files:
                if count >= max_files:
                    break

                fpath = os.path.join(root, fname)
                ext = os.path.splitext(fname)[1]

                if ext in self.supported_extensions:
                    analysis = self.analyze_file(fpath)
                    if analysis:
                        # Store relative path for cleaner output
                        rel_path = os.path.relpath(fpath, dir_path)
                        results[rel_path] = analysis
                        count += 1

            if count >= max_files:
                break

        log_step(
            logger, "ast",
            f"Analyzed {len(results)} files in {dir_path}",
            symbols=sum(len(a.symbols) for a in results.values()),
        )
        return results

    # ─────────────────────────────────────────────────────────────────────────
    #  Symbol lookup
    # ─────────────────────────────────────────────────────────────────────────

    def find_symbol(self, name: str, analyses: Dict[str, FileAnalysis]) -> List[CodeSymbol]:
        """
        Find all symbols matching a name across analysed files.

        Useful for locating a function or class mentioned in an issue.
        """
        matches = []
        for analysis in analyses.values():
            for sym in analysis.symbols:
                if sym.name == name:
                    matches.append(sym)
        return matches

    def get_file_symbols(self, analyses: Dict[str, FileAnalysis]) -> Dict[str, List[str]]:
        """
        Build a map of file → symbol names for the entire analysed codebase.
        """
        result = {}
        for rel_path, analysis in analyses.items():
            names = [s.name for s in analysis.symbols]
            if names:
                result[rel_path] = names
        return result
