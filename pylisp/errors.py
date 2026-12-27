"""Structured error types and source-span helpers for PyLisp."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SourceSpan:
    """1-based line/col and 0-based character offset span in source text."""

    line: int
    col: int
    start: int
    end: int


def extract_snippet(
    source: str, span: SourceSpan | None, max_len: int = 80
) -> str | None:
    """Return a single-line snippet for ``span`` within ``source``."""
    if span is None or not source:
        return None
    start = max(0, min(span.start, len(source)))
    end = max(start, min(span.end, len(source)))
    if start == end:
        line_start = source.rfind("\n", 0, start) + 1
        line_end = source.find("\n", start)
        if line_end == -1:
            line_end = len(source)
        raw = source[line_start:line_end].strip()
    else:
        raw = source[start:end]
    collapsed = " ".join(raw.split())
    if not collapsed:
        return None
    if len(collapsed) > max_len:
        return collapsed[: max_len - 3] + "..."
    return collapsed


class LispError(Exception):
    """Base error for all PyLisp parsing, validation, policy, and runtime failures."""

    error_type: str = "LispError"

    def __init__(
        self,
        message: str,
        span: SourceSpan | None = None,
        snippet: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.span = span
        self.snippet = snippet
        self.hint = hint

    def with_source(self, source: str) -> LispError:
        """Populate ``snippet`` from ``source`` if not already set."""
        if self.snippet is None and self.span is not None:
            self.snippet = extract_snippet(source, self.span)
        return self

    def to_dict(self) -> dict[str, Any]:
        """Serialize the error into an LLM-friendly structured dict."""
        data: dict[str, Any] = {
            "error_type": self.error_type,
            "message": self.message,
        }
        if self.span is not None:
            data["line"] = self.span.line
            data["col"] = self.span.col
        if self.snippet is not None:
            data["snippet"] = self.snippet
        if self.hint is not None:
            data["hint"] = self.hint
        return data


class LispSyntaxError(LispError):
    error_type = "SyntaxError"


class UndefinedSymbolError(LispError):
    error_type = "UndefinedSymbol"


class LispArityError(LispError):
    error_type = "ArityError"


class LispTypeError(LispError):
    error_type = "TypeError"


class PolicyViolationError(LispError):
    error_type = "PolicyError"


class BudgetExceededError(LispError):
    error_type = "BudgetExceeded"


class PlanAssertionError(LispError):
    error_type = "AssertionError"


class ToolExecutionError(LispError):
    error_type = "ToolError"
