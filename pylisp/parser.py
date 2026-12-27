"""Tokenizer, AST definitions, parser, and threading macro expander for PyLisp."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Union

from .errors import LispArityError, LispSyntaxError, SourceSpan, extract_snippet

MAX_PARSE_DEPTH = 128

_NUMBER_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_DELIMITERS = frozenset("()[]{}'")
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
_CLOSE_CHARS = frozenset(")]}")
_SIMPLE_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "b": "\b",
    "f": "\f",
}


@dataclass(frozen=True)
class Symbol:
    """An identifier symbol in the S-expression AST."""

    name: str

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Keyword:
    """A Clojure-style keyword literal stored without its leading ':'."""

    name: str

    def __repr__(self) -> str:
        return f":{self.name}"


@dataclass(frozen=True)
class SAtom:
    value: Any
    span: SourceSpan | None = None


@dataclass(frozen=True)
class SList:
    items: tuple[ASTNode, ...]
    span: SourceSpan | None = None


@dataclass(frozen=True)
class SVector:
    items: tuple[ASTNode, ...]
    span: SourceSpan | None = None


@dataclass(frozen=True)
class SMap:
    pairs: tuple[tuple[ASTNode, ASTNode], ...]
    span: SourceSpan | None = None


ASTNode = Union[SAtom, SList, SVector, SMap]


@dataclass(frozen=True)
class Token:
    kind: str  # "LPAREN", "RPAREN", "LBRACK", "RBRACK", "LBRACE", "RBRACE", "QUOTE", "STRING", "ATOM"
    value: Any
    span: SourceSpan


def _merge_spans(start: SourceSpan | None, end: SourceSpan | None) -> SourceSpan | None:
    if start is None:
        return end
    if end is None:
        return start
    return SourceSpan(line=start.line, col=start.col, start=start.start, end=end.end)


def _classify_atom(raw: str, span: SourceSpan, source: str) -> Any:
    if raw in ("true", "#t"):
        return True
    if raw in ("false", "#f"):
        return False
    if raw in ("nil", "null"):
        return None
    if raw.startswith(":"):
        if len(raw) == 1:
            raise LispSyntaxError(
                "Empty keyword ':' is not allowed.",
                span=span,
                snippet=extract_snippet(source, span),
                hint="Provide a keyword name such as :status or :id.",
            )
        return Keyword(raw[1:])
    if _NUMBER_RE.match(raw):
        if "." in raw or "e" in raw or "E" in raw:
            val = float(raw)
            if not math.isfinite(val):
                raise LispSyntaxError(
                    f"Non-finite number literal '{raw}'.",
                    span=span,
                    snippet=extract_snippet(source, span),
                )
            return val
        return int(raw)
    return Symbol(raw)


def tokenize(source: str) -> list[Token]:
    """Tokenize ``source`` into tokens carrying exact source spans."""
    if not isinstance(source, str):
        raise LispSyntaxError("Plan expression must be a string.")

    tokens: list[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    def advance(ch: str) -> None:
        nonlocal i, line, col
        i += 1
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1

    while i < n:
        ch = source[i]

        # Whitespace and commas are separators.
        if ch.isspace() or ch == ",":
            advance(ch)
            continue

        # Line comment to newline or EOF.
        if ch == ";":
            while i < n and source[i] != "\n":
                advance(source[i])
            continue

        start_idx, start_line, start_col = i, line, col

        if ch in _DELIMITERS:
            advance(ch)
            span = SourceSpan(start_line, start_col, start_idx, i)
            kind_map = {
                "(": "LPAREN",
                ")": "RPAREN",
                "[": "LBRACK",
                "]": "RBRACK",
                "{": "LBRACE",
                "}": "RBRACE",
                "'": "QUOTE",
            }
            tokens.append(Token(kind_map[ch], ch, span))
            continue

        if ch == '"':
            advance(ch)
            chars: list[str] = []
            closed = False
            while i < n:
                c = source[i]
                if c == '"':
                    advance(c)
                    closed = True
                    break
                if c == "\\":
                    esc_start, esc_line, esc_col = i, line, col
                    advance(c)
                    if i >= n:
                        esc_span = SourceSpan(esc_line, esc_col, esc_start, i)
                        raise LispSyntaxError(
                            "Unterminated escape sequence in string literal.",
                            span=esc_span,
                            snippet=extract_snippet(source, esc_span),
                        )
                    nxt = source[i]
                    if nxt in _SIMPLE_ESCAPES:
                        chars.append(_SIMPLE_ESCAPES[nxt])
                        advance(nxt)
                    elif nxt == "u":
                        advance(nxt)
                        hex_digits = source[i : i + 4]
                        if len(hex_digits) < 4 or not all(
                            h in "0123456789abcdefABCDEF" for h in hex_digits
                        ):
                            esc_span = SourceSpan(
                                esc_line, esc_col, esc_start, min(n, i + 4)
                            )
                            raise LispSyntaxError(
                                f"Invalid \\u escape sequence '\\u{hex_digits}'.",
                                span=esc_span,
                                snippet=extract_snippet(source, esc_span),
                                hint="Use four hex digits, e.g. \\u0041.",
                            )
                        chars.append(chr(int(hex_digits, 16)))
                        for h in hex_digits:
                            advance(h)
                    else:
                        esc_span = SourceSpan(esc_line, esc_col, esc_start, i + 1)
                        raise LispSyntaxError(
                            f"Unknown escape sequence '\\{nxt}' in string literal.",
                            span=esc_span,
                            snippet=extract_snippet(source, esc_span),
                        )
                else:
                    chars.append(c)
                    advance(c)
            if not closed:
                span = SourceSpan(start_line, start_col, start_idx, i)
                raise LispSyntaxError(
                    "Unterminated string literal.",
                    span=span,
                    snippet=extract_snippet(source, span),
                    hint='Add a closing double quote (").',
                )
            span = SourceSpan(start_line, start_col, start_idx, i)
            tokens.append(Token("STRING", "".join(chars), span))
            continue

        # Atom (number, bool, nil, keyword, or symbol).
        while (
            i < n
            and not source[i].isspace()
            and source[i] not in _DELIMITERS
            and source[i] not in (",", ";", '"')
        ):
            advance(source[i])
        raw = source[start_idx:i]
        span = SourceSpan(start_line, start_col, start_idx, i)
        tokens.append(Token("ATOM", _classify_atom(raw, span, source), span))

    return tokens


class _Parser:
    def __init__(self, tokens: list[Token], source: str) -> None:
        self.tokens = tokens
        self.source = source
        self.pos = 0

    def peek(self) -> Token | None:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def next(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_all(self) -> list[ASTNode]:
        forms: list[ASTNode] = []
        while self.peek() is not None:
            forms.append(self.parse_form(0))
        return forms

    def parse_form(self, depth: int) -> ASTNode:
        if depth > MAX_PARSE_DEPTH:
            tok = self.peek()
            span = tok.span if tok else None
            raise LispSyntaxError(
                f"Maximum nesting depth ({MAX_PARSE_DEPTH}) exceeded while parsing.",
                span=span,
                snippet=extract_snippet(self.source, span),
            )
        tok = self.peek()
        if tok is None:
            raise LispSyntaxError("Unexpected end of input.")

        if tok.kind == "LPAREN":
            return self._parse_seq(depth, "(", ")", SList)
        if tok.kind == "LBRACK":
            return self._parse_seq(depth, "[", "]", SVector)
        if tok.kind == "LBRACE":
            return self._parse_map(depth)
        if tok.kind == "QUOTE":
            q_tok = self.next()
            if self.peek() is None:
                raise LispSyntaxError(
                    "Expected expression after quote (').",
                    span=q_tok.span,
                    snippet=extract_snippet(self.source, q_tok.span),
                )
            quoted = self.parse_form(depth + 1)
            return SList(
                items=(SAtom(Symbol("quote"), q_tok.span), quoted),
                span=_merge_spans(q_tok.span, quoted.span),
            )
        if tok.value in _CLOSE_CHARS:
            raise LispSyntaxError(
                f"Unexpected closing delimiter '{tok.value}'.",
                span=tok.span,
                snippet=extract_snippet(self.source, tok.span),
            )

        self.next()
        return SAtom(tok.value, tok.span)

    def _parse_seq(
        self,
        depth: int,
        open_ch: str,
        close_ch: str,
        node_cls: type[SList] | type[SVector],
    ) -> ASTNode:
        open_tok = self.next()
        items: list[ASTNode] = []
        while True:
            tok = self.peek()
            if tok is None:
                raise LispSyntaxError(
                    f"Unclosed '{open_ch}' delimiter (expected '{close_ch}').",
                    span=open_tok.span,
                    snippet=extract_snippet(self.source, open_tok.span),
                )
            if tok.value == close_ch and tok.kind in ("RPAREN", "RBRACK", "RBRACE"):
                close_tok = self.next()
                return node_cls(tuple(items), _merge_spans(open_tok.span, close_tok.span))
            if tok.kind in ("RPAREN", "RBRACK", "RBRACE"):
                raise LispSyntaxError(
                    f"Mismatched delimiter: expected '{close_ch}' to close '{open_ch}', got '{tok.value}'.",
                    span=tok.span,
                    snippet=extract_snippet(self.source, tok.span),
                )
            items.append(self.parse_form(depth + 1))

    def _parse_map(self, depth: int) -> SMap:
        open_tok = self.next()
        items: list[ASTNode] = []
        while True:
            tok = self.peek()
            if tok is None:
                raise LispSyntaxError(
                    "Unclosed '{' map literal (expected '}').",
                    span=open_tok.span,
                    snippet=extract_snippet(self.source, open_tok.span),
                )
            if tok.kind == "RBRACE":
                close_tok = self.next()
                break
            if tok.kind in ("RPAREN", "RBRACK"):
                raise LispSyntaxError(
                    f"Mismatched delimiter: expected '}}' to close '{{', got '{tok.value}'.",
                    span=tok.span,
                    snippet=extract_snippet(self.source, tok.span),
                )
            items.append(self.parse_form(depth + 1))

        if len(items) % 2 != 0:
            span = _merge_spans(open_tok.span, close_tok.span)
            raise LispSyntaxError(
                f"Map literal must contain an even number of forms (got {len(items)}).",
                span=span,
                snippet=extract_snippet(self.source, span),
                hint="Provide key-value pairs like {:key value}.",
            )
        pairs = tuple((items[idx], items[idx + 1]) for idx in range(0, len(items), 2))
        return SMap(pairs, _merge_spans(open_tok.span, close_tok.span))


def parse_all(source: str) -> list[ASTNode]:
    """Parse ``source`` into a list of top-level AST nodes."""
    tokens = tokenize(source)
    if not tokens:
        raise LispSyntaxError(
            "Empty plan expression.",
            hint="Provide at least one S-expression, e.g. (+ 1 2).",
        )
    return _Parser(tokens, source).parse_all()


def parse(source: str) -> ASTNode:
    """Parse ``source`` into a single AST node (wrapping multiple forms in ``do``)."""
    forms = parse_all(source)
    if len(forms) == 1:
        return forms[0]
    span = _merge_spans(forms[0].span, forms[-1].span)
    return SList((SAtom(Symbol("do"), forms[0].span), *forms), span=span)


def expand_macros(node: ASTNode, depth: int = 0) -> ASTNode:
    """Expand threading macros (``->`` and ``->>``) while leaving ``quote`` untouched."""
    if depth > MAX_PARSE_DEPTH:
        raise LispSyntaxError(
            f"Maximum macro expansion depth ({MAX_PARSE_DEPTH}) exceeded.",
            span=node.span,
        )

    if isinstance(node, SAtom):
        return node
    if isinstance(node, SVector):
        return SVector(
            tuple(expand_macros(item, depth + 1) for item in node.items),
            span=node.span,
        )
    if isinstance(node, SMap):
        return SMap(
            tuple(
                (expand_macros(k, depth + 1), expand_macros(v, depth + 1))
                for k, v in node.pairs
            ),
            span=node.span,
        )

    # SList
    if not node.items:
        return node

    head = node.items[0]
    if isinstance(head, SAtom) and isinstance(head.value, Symbol):
        if head.value.name == "quote":
            return node
        if head.value.name in ("->", "->>"):
            if len(node.items) < 2:
                raise LispArityError(
                    f"'{head.value.name}' requires at least 1 argument.",
                    span=node.span,
                    hint=f"Usage: ({head.value.name} initial-value step1 step2 ...)",
                )
            thread_last = head.value.name == "->>"
            acc = expand_macros(node.items[1], depth + 1)
            for raw_step in node.items[2:]:
                step = expand_macros(raw_step, depth + 1)
                step_span = _merge_spans(acc.span, step.span) or step.span
                if isinstance(step, SList) and step.items:
                    if thread_last:
                        acc = SList((*step.items, acc), span=step_span)
                    else:
                        acc = SList((step.items[0], acc, *step.items[1:]), span=step_span)
                else:
                    acc = SList((step, acc), span=step_span)
            return acc

    return SList(
        tuple(expand_macros(item, depth + 1) for item in node.items),
        span=node.span,
    )


def parse_and_expand(source: str) -> ASTNode:
    """Parse ``source`` and expand built-in macros (``->`` and ``->>``)."""
    try:
        return expand_macros(parse(source))
    except LispSyntaxError as err:
        raise err.with_source(source)
    except LispArityError as err:
        raise err.with_source(source)
