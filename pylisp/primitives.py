"""Effect tiers, tool registry, pure built-in primitives, and workspace read tools."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from .errors import (
    BudgetExceededError,
    LispArityError,
    LispTypeError,
    PlanAssertionError,
    PolicyViolationError,
    SourceSpan,
    ToolExecutionError,
)
from .parser import Keyword

SPECIAL_FORMS = frozenset(
    {
        "quote",
        "if",
        "cond",
        "and",
        "or",
        "let",
        "fn",
        "lambda",
        "define",
        "def",
        "do",
        "->",
        "->>",
    }
)

_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "venv", "node_modules"})


class EffectTier(str, Enum):
    """Side-effect classification for registered primitives and tools."""

    PURE = "pure"
    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"


EFFECT_RANK: dict[EffectTier, int] = {
    EffectTier.PURE: 0,
    EffectTier.READ: 1,
    EffectTier.WRITE: 2,
    EffectTier.DESTRUCTIVE: 3,
}


def parse_effect_tier(value: EffectTier | str) -> EffectTier:
    if isinstance(value, EffectTier):
        return value
    try:
        return EffectTier(str(value).lower())
    except ValueError as exc:
        valid = ", ".join(t.value for t in EffectTier)
        raise PolicyViolationError(
            f"Unknown effect tier '{value}'. Valid tiers: {valid}."
        ) from exc


@dataclass(frozen=True)
class ToolSpec:
    """Metadata and callable binding for a single Lisp primitive or external tool."""

    name: str
    fn: Callable[..., Any]
    effect: EffectTier = EffectTier.PURE
    doc: str = ""
    signature: str = ""
    category: str = "general"
    min_arity: int = 0
    max_arity: int | None = None
    needs_ctx: bool = False


class ToolRegistry:
    """Explicit whitelist mapping symbol names to ``ToolSpec`` entries."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in SPECIAL_FORMS:
            raise ValueError(
                f"Cannot register tool '{spec.name}': name collides with a special form."
            )
        self._tools[spec.name] = spec
        return spec

    def register_tool(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        effect: EffectTier = EffectTier.READ,
        doc: str = "",
        signature: str = "",
        category: str = "tools",
        min_arity: int = 0,
        max_arity: int | None = None,
    ) -> ToolSpec:
        spec = ToolSpec(
            name=name,
            fn=fn,
            effect=effect,
            doc=doc,
            signature=signature,
            category=category,
            min_arity=min_arity,
            max_arity=max_arity,
            needs_ctx=False,
        )
        return self.register(spec)

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._tools

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def values(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def describe(self, category: str | None = None) -> list[dict[str, Any]]:
        specs = sorted(self._tools.values(), key=lambda s: (s.category, s.name))
        if category is not None:
            specs = [s for s in specs if s.category == category]
        return [
            {
                "name": s.name,
                "category": s.category,
                "effect": s.effect.value,
                "signature": s.signature,
                "doc": s.doc,
            }
            for s in specs
        ]

    def clone(self) -> ToolRegistry:
        copy = ToolRegistry()
        copy._tools = dict(self._tools)
        return copy


# ---------------------------------------------------------------------------
# Shared value & validation helpers
# ---------------------------------------------------------------------------


def is_number(x: Any) -> bool:
    """Return True for int/float excluding Python bool."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def is_truthy(x: Any) -> bool:
    """Clojure-style truthiness: only False and None are falsy."""
    return x is not False and x is not None


def lisp_eq(a: Any, b: Any) -> bool:
    """Equality that keeps bools distinct from ints (unlike Python's 1 == True)."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a is b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(lisp_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) != len(b):
            return False
        for k, v in a.items():
            if k not in b or not lisp_eq(v, b[k]):
                return False
        return True
    if is_number(a) and is_number(b):
        return a == b
    return type(a) is type(b) and a == b


def normalize_key(k: Any, span: SourceSpan | None = None) -> Any:
    if isinstance(k, Keyword):
        return k.name
    if isinstance(k, (str, int, float, bool)):
        return k
    if k is None:
        return None
    raise LispTypeError(
        f"Unhashable map key of type '{type(k).__name__}'.",
        span=span,
    )


def require_number(x: Any, op: str, span: SourceSpan | None) -> int | float:
    if not is_number(x):
        raise LispTypeError(
            f"'{op}' expected a number, got '{type(x).__name__}' ({x!r}).",
            span=span,
        )
    return x


def require_int(x: Any, op: str, span: SourceSpan | None) -> int:
    if not is_int(x):
        raise LispTypeError(
            f"'{op}' expected an integer, got '{type(x).__name__}' ({x!r}).",
            span=span,
        )
    return x


def require_list(x: Any, op: str, span: SourceSpan | None) -> list[Any]:
    if not isinstance(x, list):
        raise LispTypeError(
            f"'{op}' expected a list/vector, got '{type(x).__name__}'.",
            span=span,
        )
    return x


def require_dict(x: Any, op: str, span: SourceSpan | None) -> dict[Any, Any]:
    if not isinstance(x, dict):
        raise LispTypeError(
            f"'{op}' expected a map, got '{type(x).__name__}'.",
            span=span,
        )
    return x


def require_str(x: Any, op: str, span: SourceSpan | None) -> str:
    if not isinstance(x, str):
        raise LispTypeError(
            f"'{op}' expected a string, got '{type(x).__name__}'.",
            span=span,
        )
    return x


def format_lisp_str(val: Any) -> str:
    if val is None:
        return ""
    if val is True:
        return "true"
    if val is False:
        return "false"
    if isinstance(val, Keyword):
        return f":{val.name}"
    if isinstance(val, str):
        return val
    return str(val)


def _check_finite_number(val: int | float, op: str, span: SourceSpan | None) -> int | float:
    if isinstance(val, float) and not math.isfinite(val):
        raise BudgetExceededError(
            f"'{op}' produced a non-finite number ({val}).",
            span=span,
        )
    return val


def _get_item(obj: Any, key: Any, default: Any, span: SourceSpan | None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        norm = normalize_key(key, span)
        return obj.get(norm, default)
    if isinstance(obj, (list, str)):
        if is_int(key) and 0 <= key < len(obj):
            return obj[key]
        return default
    return default


# ---------------------------------------------------------------------------
# Pure built-in primitives
# ---------------------------------------------------------------------------


def _make_pure(
    name: str,
    fn: Callable[..., Any],
    *,
    category: str,
    signature: str,
    doc: str,
    min_arity: int = 0,
    max_arity: int | None = None,
    needs_ctx: bool = True,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        fn=fn,
        effect=EffectTier.PURE,
        category=category,
        signature=signature,
        doc=doc,
        min_arity=min_arity,
        max_arity=max_arity,
        needs_ctx=needs_ctx,
    )


def register_default_primitives(registry: ToolRegistry) -> ToolRegistry:
    """Register pure math, logic, collection, map, string, JSON, and rule primitives."""

    def add_spec(spec: ToolSpec) -> None:
        registry.register(spec)

    # --- Math ---
    def _add(ctx: Any, span: SourceSpan | None, *args: Any) -> int | float:
        total: int | float = 0
        for a in args:
            total = total + require_number(a, "+", span)
        return _check_finite_number(total, "+", span)

    def _sub(ctx: Any, span: SourceSpan | None, *args: Any) -> int | float:
        if len(args) == 1:
            return -require_number(args[0], "-", span)
        acc = require_number(args[0], "-", span)
        for a in args[1:]:
            acc = acc - require_number(a, "-", span)
        return _check_finite_number(acc, "-", span)

    def _mul(ctx: Any, span: SourceSpan | None, *args: Any) -> int | float:
        acc: int | float = 1
        for a in args:
            acc = acc * require_number(a, "*", span)
        return _check_finite_number(acc, "*", span)

    def _div(ctx: Any, span: SourceSpan | None, *args: Any) -> int | float:
        if len(args) == 1:
            denom = require_number(args[0], "/", span)
            if denom == 0:
                raise LispTypeError("Division by zero.", span=span)
            return _check_finite_number(1 / denom, "/", span)
        acc = require_number(args[0], "/", span)
        for a in args[1:]:
            denom = require_number(a, "/", span)
            if denom == 0:
                raise LispTypeError("Division by zero.", span=span)
            acc = acc / denom
        return _check_finite_number(acc, "/", span)

    def _floordiv(ctx: Any, span: SourceSpan | None, a: Any, b: Any) -> int | float:
        na, nb = require_number(a, "//", span), require_number(b, "//", span)
        if nb == 0:
            raise LispTypeError("Division by zero.", span=span)
        return _check_finite_number(na // nb, "//", span)

    def _mod(ctx: Any, span: SourceSpan | None, a: Any, b: Any) -> int | float:
        na, nb = require_number(a, "mod", span), require_number(b, "mod", span)
        if nb == 0:
            raise LispTypeError("Modulo by zero.", span=span)
        return na % nb

    def _abs(ctx: Any, span: SourceSpan | None, x: Any) -> int | float:
        return abs(require_number(x, "abs", span))

    def _min(ctx: Any, span: SourceSpan | None, *args: Any) -> Any:
        seq = args[0] if len(args) == 1 and isinstance(args[0], list) else list(args)
        if not seq:
            raise LispArityError("'min' requires at least one value.", span=span)
        try:
            return min(seq)
        except TypeError as exc:
            raise LispTypeError(f"Cannot compare values in 'min': {exc}", span=span) from exc

    def _max(ctx: Any, span: SourceSpan | None, *args: Any) -> Any:
        seq = args[0] if len(args) == 1 and isinstance(args[0], list) else list(args)
        if not seq:
            raise LispArityError("'max' requires at least one value.", span=span)
        try:
            return max(seq)
        except TypeError as exc:
            raise LispTypeError(f"Cannot compare values in 'max': {exc}", span=span) from exc

    def _round(ctx: Any, span: SourceSpan | None, *args: Any) -> int | float:
        val = require_number(args[0], "round", span)
        if len(args) == 1:
            return round(val)
        digits = require_int(args[1], "round", span)
        return round(val, digits)

    def _floor(ctx: Any, span: SourceSpan | None, x: Any) -> int:
        return math.floor(require_number(x, "floor", span))

    def _ceil(ctx: Any, span: SourceSpan | None, x: Any) -> int:
        return math.ceil(require_number(x, "ceil", span))

    def _pow(ctx: Any, span: SourceSpan | None, base: Any, exp: Any) -> int | float:
        nb = require_number(base, "pow", span)
        ne = require_number(exp, "pow", span)
        if abs(ne) > 1000:
            raise BudgetExceededError(
                f"'pow' exponent magnitude exceeds limit (1000): {ne}.",
                span=span,
            )
        if is_int(nb) and abs(nb) > 10**6 and ne > 10:
            raise BudgetExceededError(
                "'pow' integer base/exponent exceeds safety budget.",
                span=span,
            )
        try:
            result = nb**ne
        except ZeroDivisionError as exc:
            raise LispTypeError("Zero cannot be raised to a negative power.", span=span) from exc
        except OverflowError as exc:
            raise BudgetExceededError("'pow' result overflowed.", span=span) from exc
        if isinstance(result, complex):
            raise LispTypeError("'pow' produced a complex number.", span=span)
        return _check_finite_number(result, "pow", span)

    def _sum(ctx: Any, span: SourceSpan | None, coll: Any) -> int | float:
        items = require_list(coll, "sum", span)
        total: int | float = 0
        for item in items:
            ctx.charge_step(span)
            total = total + require_number(item, "sum", span)
        return _check_finite_number(total, "sum", span)

    for spec in (
        _make_pure("+", _add, category="math", signature="(+ n ...)", doc="Sum numbers."),
        _make_pure("-", _sub, category="math", signature="(- n ...)", doc="Negate or subtract numbers.", min_arity=1),
        _make_pure("*", _mul, category="math", signature="(* n ...)", doc="Multiply numbers."),
        _make_pure("/", _div, category="math", signature="(/ n ...)", doc="Divide numbers.", min_arity=1),
        _make_pure("//", _floordiv, category="math", signature="(// a b)", doc="Floor division.", min_arity=2, max_arity=2),
        _make_pure("mod", _mod, category="math", signature="(mod a b)", doc="Modulo remainder.", min_arity=2, max_arity=2),
        _make_pure("abs", _abs, category="math", signature="(abs n)", doc="Absolute value.", min_arity=1, max_arity=1),
        _make_pure("min", _min, category="math", signature="(min x ...)", doc="Minimum value or min of list.", min_arity=1),
        _make_pure("max", _max, category="math", signature="(max x ...)", doc="Maximum value or max of list.", min_arity=1),
        _make_pure("round", _round, category="math", signature="(round n [digits])", doc="Round a number.", min_arity=1, max_arity=2),
        _make_pure("floor", _floor, category="math", signature="(floor n)", doc="Floor to integer.", min_arity=1, max_arity=1),
        _make_pure("ceil", _ceil, category="math", signature="(ceil n)", doc="Ceiling to integer.", min_arity=1, max_arity=1),
        _make_pure("pow", _pow, category="math", signature="(pow base exp)", doc="Exponentiation with safety bounds.", min_arity=2, max_arity=2),
        _make_pure("sum", _sum, category="math", signature="(sum coll)", doc="Sum a list of numbers.", min_arity=1, max_arity=1),
    ):
        add_spec(spec)

    # --- Comparison & Predicates ---
    def _eq(ctx: Any, span: SourceSpan | None, *args: Any) -> bool:
        return all(lisp_eq(args[0], other) for other in args[1:])

    def _neq(ctx: Any, span: SourceSpan | None, a: Any, b: Any) -> bool:
        return not lisp_eq(a, b)

    def _cmp_chain(op_name: str, cmp_fn: Callable[[Any, Any], bool]) -> Callable[..., bool]:
        def _inner(ctx: Any, span: SourceSpan | None, *args: Any) -> bool:
            try:
                for a, b in zip(args, args[1:]):
                    if type(a) is bool or type(b) is bool:
                        raise LispTypeError(
                            f"'{op_name}' does not support boolean operands.",
                            span=span,
                        )
                    if not cmp_fn(a, b):
                        return False
            except TypeError as exc:
                raise LispTypeError(
                    f"Cannot compare values with '{op_name}': {exc}",
                    span=span,
                ) from exc
            return True

        return _inner

    def _not(ctx: Any, span: SourceSpan | None, x: Any) -> bool:
        return not is_truthy(x)

    def _is_nil(ctx: Any, span: SourceSpan | None, x: Any) -> bool:
        return x is None

    def _is_some(ctx: Any, span: SourceSpan | None, x: Any) -> bool:
        return x is not None

    def _is_empty(ctx: Any, span: SourceSpan | None, x: Any) -> bool:
        if x is None:
            return True
        if isinstance(x, (list, dict, str)):
            return len(x) == 0
        raise LispTypeError(f"'empty?' unsupported for type '{type(x).__name__}'.", span=span)

    def _is_number(ctx: Any, span: SourceSpan | None, x: Any) -> bool:
        return is_number(x)

    def _is_str(ctx: Any, span: SourceSpan | None, x: Any) -> bool:
        return isinstance(x, str)

    def _is_list(ctx: Any, span: SourceSpan | None, x: Any) -> bool:
        return isinstance(x, list)

    def _is_map(ctx: Any, span: SourceSpan | None, x: Any) -> bool:
        return isinstance(x, dict)

    def _is_bool(ctx: Any, span: SourceSpan | None, x: Any) -> bool:
        return isinstance(x, bool)

    def _is_fn(ctx: Any, span: SourceSpan | None, x: Any) -> bool:
        return isinstance(x, (ToolSpec, Keyword)) or hasattr(x, "params")

    for spec in (
        _make_pure("=", _eq, category="logic", signature="(= a b ...)", doc="Structural equality (bool != int).", min_arity=2),
        _make_pure("!=", _neq, category="logic", signature="(!= a b)", doc="Structural inequality.", min_arity=2, max_arity=2),
        _make_pure("not=", _neq, category="logic", signature="(not= a b)", doc="Alias for !=.", min_arity=2, max_arity=2),
        _make_pure("<", _cmp_chain("<", lambda a, b: a < b), category="logic", signature="(< a b ...)", doc="Strictly increasing.", min_arity=2),
        _make_pure("<=", _cmp_chain("<=", lambda a, b: a <= b), category="logic", signature="(<= a b ...)", doc="Non-decreasing.", min_arity=2),
        _make_pure(">", _cmp_chain(">", lambda a, b: a > b), category="logic", signature="(> a b ...)", doc="Strictly decreasing.", min_arity=2),
        _make_pure(">=", _cmp_chain(">=", lambda a, b: a >= b), category="logic", signature="(>= a b ...)", doc="Non-increasing.", min_arity=2),
        _make_pure("not", _not, category="logic", signature="(not x)", doc="Logical negation.", min_arity=1, max_arity=1),
        _make_pure("nil?", _is_nil, category="predicates", signature="(nil? x)", doc="True if x is nil.", min_arity=1, max_arity=1),
        _make_pure("some?", _is_some, category="predicates", signature="(some? x)", doc="True if x is not nil.", min_arity=1, max_arity=1),
        _make_pure("empty?", _is_empty, category="predicates", signature="(empty? x)", doc="True if nil or empty collection/string.", min_arity=1, max_arity=1),
        _make_pure("number?", _is_number, category="predicates", signature="(number? x)", doc="True for int/float (not bool).", min_arity=1, max_arity=1),
        _make_pure("string?", _is_str, category="predicates", signature="(string? x)", doc="True if x is a string.", min_arity=1, max_arity=1),
        _make_pure("list?", _is_list, category="predicates", signature="(list? x)", doc="True if x is a list/vector.", min_arity=1, max_arity=1),
        _make_pure("map?", _is_map, category="predicates", signature="(map? x)", doc="True if x is a map.", min_arity=1, max_arity=1),
        _make_pure("bool?", _is_bool, category="predicates", signature="(bool? x)", doc="True if x is a boolean.", min_arity=1, max_arity=1),
        _make_pure("fn?", _is_fn, category="predicates", signature="(fn? x)", doc="True if x is callable.", min_arity=1, max_arity=1),
    ):
        add_spec(spec)

    # --- Collections ---
    def _list(ctx: Any, span: SourceSpan | None, *args: Any) -> list[Any]:
        ctx.check_collection_size(len(args), span)
        return list(args)

    def _dict(ctx: Any, span: SourceSpan | None, *args: Any) -> dict[Any, Any]:
        if len(args) % 2 != 0:
            raise LispArityError(
                f"Map constructor requires an even number of arguments (got {len(args)}).",
                span=span,
            )
        ctx.check_collection_size(len(args) // 2, span)
        out: dict[Any, Any] = {}
        for i in range(0, len(args), 2):
            out[normalize_key(args[i], span)] = args[i + 1]
        return out

    async def _map(ctx: Any, span: SourceSpan | None, fn: Any, coll: Any) -> list[Any]:
        items = require_list(coll, "map", span)
        ctx.check_collection_size(len(items), span)
        out: list[Any] = []
        for item in items:
            ctx.charge_step(span)
            out.append(await ctx.apply(fn, [item], span))
        return out

    async def _filter(ctx: Any, span: SourceSpan | None, pred: Any, coll: Any) -> list[Any]:
        items = require_list(coll, "filter", span)
        out: list[Any] = []
        for item in items:
            ctx.charge_step(span)
            if is_truthy(await ctx.apply(pred, [item], span)):
                out.append(item)
        return out

    async def _reduce(ctx: Any, span: SourceSpan | None, *args: Any) -> Any:
        if len(args) == 2:
            fn, coll = args
            items = require_list(coll, "reduce", span)
            if not items:
                raise LispTypeError("'reduce' on empty list requires an initial value.", span=span)
            acc = items[0]
            rest = items[1:]
        else:
            fn, acc, coll = args
            rest = require_list(coll, "reduce", span)
        for item in rest:
            ctx.charge_step(span)
            acc = await ctx.apply(fn, [acc, item], span)
        return acc

    def _sort(ctx: Any, span: SourceSpan | None, coll: Any) -> list[Any]:
        items = require_list(coll, "sort", span)
        ctx.check_collection_size(len(items), span)
        try:
            return sorted(items)
        except TypeError as exc:
            raise LispTypeError(f"Cannot sort values: {exc}", span=span) from exc

    async def _sort_by(ctx: Any, span: SourceSpan | None, key_fn: Any, coll: Any) -> list[Any]:
        items = require_list(coll, "sort-by", span)
        ctx.check_collection_size(len(items), span)
        keyed: list[tuple[Any, int, Any]] = []
        for idx, item in enumerate(items):
            ctx.charge_step(span)
            key = await ctx.apply(key_fn, [item], span)
            keyed.append((key, idx, item))
        try:
            keyed.sort(key=lambda t: (t[0], t[1]))
        except TypeError as exc:
            raise LispTypeError(f"Cannot compare sort keys in 'sort-by': {exc}", span=span) from exc
        return [t[2] for t in keyed]

    async def _group_by(
        ctx: Any, span: SourceSpan | None, key_fn: Any, coll: Any
    ) -> dict[Any, list[Any]]:
        items = require_list(coll, "group-by", span)
        groups: dict[Any, list[Any]] = {}
        for item in items:
            ctx.charge_step(span)
            key = normalize_key(await ctx.apply(key_fn, [item], span), span)
            groups.setdefault(key, []).append(item)
        return groups

    def _reverse(ctx: Any, span: SourceSpan | None, coll: Any) -> list[Any] | str:
        if isinstance(coll, str):
            return coll[::-1]
        items = require_list(coll, "reverse", span)
        ctx.check_collection_size(len(items), span)
        return list(reversed(items))

    def _take(ctx: Any, span: SourceSpan | None, n: Any, coll: Any) -> list[Any] | str:
        count = require_int(n, "take", span)
        if count <= 0:
            return "" if isinstance(coll, str) else []
        if isinstance(coll, str):
            return coll[:count]
        items = require_list(coll, "take", span)
        return items[:count]

    def _drop(ctx: Any, span: SourceSpan | None, n: Any, coll: Any) -> list[Any] | str:
        count = require_int(n, "drop", span)
        if count <= 0:
            return coll if isinstance(coll, str) else list(require_list(coll, "drop", span))
        if isinstance(coll, str):
            return coll[count:]
        items = require_list(coll, "drop", span)
        return items[count:]

    def _first(ctx: Any, span: SourceSpan | None, coll: Any) -> Any:
        if coll is None:
            return None
        items = require_list(coll, "first", span)
        return items[0] if items else None

    def _last(ctx: Any, span: SourceSpan | None, coll: Any) -> Any:
        if coll is None:
            return None
        items = require_list(coll, "last", span)
        return items[-1] if items else None

    def _rest(ctx: Any, span: SourceSpan | None, coll: Any) -> list[Any]:
        if coll is None:
            return []
        return require_list(coll, "rest", span)[1:]

    def _nth(ctx: Any, span: SourceSpan | None, *args: Any) -> Any:
        coll, idx = args[0], require_int(args[1], "nth", span)
        has_default = len(args) == 3
        if isinstance(coll, (list, str)):
            if 0 <= idx < len(coll):
                return coll[idx]
            if has_default:
                return args[2]
            raise LispTypeError(f"Index {idx} out of bounds for length {len(coll)}.", span=span)
        raise LispTypeError(f"'nth' expected a list or string, got '{type(coll).__name__}'.", span=span)

    def _concat(ctx: Any, span: SourceSpan | None, *args: Any) -> list[Any]:
        out: list[Any] = []
        for coll in args:
            items = require_list(coll, "concat", span)
            ctx.check_collection_size(len(out) + len(items), span)
            out.extend(items)
        return out

    def _append(ctx: Any, span: SourceSpan | None, coll: Any, item: Any) -> list[Any]:
        items = require_list(coll, "append", span)
        ctx.check_collection_size(len(items) + 1, span)
        return [*items, item]

    def _flatten(ctx: Any, span: SourceSpan | None, coll: Any) -> list[Any]:
        items = require_list(coll, "flatten", span)
        out: list[Any] = []
        for item in items:
            ctx.charge_step(span)
            if isinstance(item, list):
                ctx.check_collection_size(len(out) + len(item), span)
                out.extend(item)
            else:
                ctx.check_collection_size(len(out) + 1, span)
                out.append(item)
        return out

    def _distinct(ctx: Any, span: SourceSpan | None, coll: Any) -> list[Any]:
        items = require_list(coll, "distinct", span)
        out: list[Any] = []
        for item in items:
            ctx.charge_step(span)
            if not any(lisp_eq(existing, item) for existing in out):
                out.append(item)
        return out

    def _range(ctx: Any, span: SourceSpan | None, *args: Any) -> list[int]:
        if len(args) == 1:
            start, stop, step = 0, require_int(args[0], "range", span), 1
        elif len(args) == 2:
            start = require_int(args[0], "range", span)
            stop = require_int(args[1], "range", span)
            step = 1
        else:
            start = require_int(args[0], "range", span)
            stop = require_int(args[1], "range", span)
            step = require_int(args[2], "range", span)
        if step == 0:
            raise LispTypeError("'range' step cannot be zero.", span=span)
        if step > 0:
            size = max(0, (stop - start + step - 1) // step)
        else:
            size = max(0, (start - stop - step - 1) // (-step))
        ctx.check_collection_size(size, span)
        out: list[int] = []
        for val in range(start, stop, step):
            ctx.charge_step(span)
            out.append(val)
        return out

    def _zip(ctx: Any, span: SourceSpan | None, *args: Any) -> list[list[Any]]:
        lists = [require_list(a, "zip", span) for a in args]
        if not lists:
            return []
        size = min(len(lst) for lst in lists)
        ctx.check_collection_size(size, span)
        return [list(row) for row in zip(*lists)]

    def _count(ctx: Any, span: SourceSpan | None, coll: Any) -> int:
        if coll is None:
            return 0
        if isinstance(coll, (list, dict, str)):
            return len(coll)
        raise LispTypeError(f"'count' unsupported for type '{type(coll).__name__}'.", span=span)

    def _contains(ctx: Any, span: SourceSpan | None, coll: Any, target: Any) -> bool:
        if coll is None:
            return False
        if isinstance(coll, dict):
            return normalize_key(target, span) in coll
        if isinstance(coll, list):
            return any(lisp_eq(item, target) for item in coll)
        if isinstance(coll, str):
            return require_str(target, "contains?", span) in coll
        raise LispTypeError(f"'contains?' unsupported for type '{type(coll).__name__}'.", span=span)

    async def _any(ctx: Any, span: SourceSpan | None, pred: Any, coll: Any) -> bool:
        items = require_list(coll, "any?", span)
        for item in items:
            ctx.charge_step(span)
            if is_truthy(await ctx.apply(pred, [item], span)):
                return True
        return False

    async def _all(ctx: Any, span: SourceSpan | None, pred: Any, coll: Any) -> bool:
        items = require_list(coll, "all?", span)
        for item in items:
            ctx.charge_step(span)
            if not is_truthy(await ctx.apply(pred, [item], span)):
                return False
        return True

    for spec in (
        _make_pure("list", _list, category="collections", signature="(list x ...)", doc="Create a list."),
        _make_pure("vec", _list, category="collections", signature="(vec x ...)", doc="Alias for list."),
        _make_pure("dict", _dict, category="collections", signature="(dict k v ...)", doc="Create a map from key/value pairs."),
        _make_pure("hash-map", _dict, category="collections", signature="(hash-map k v ...)", doc="Alias for dict."),
        _make_pure("map", _map, category="collections", signature="(map f coll)", doc="Apply f to each element.", min_arity=2, max_arity=2),
        _make_pure("filter", _filter, category="collections", signature="(filter pred coll)", doc="Keep elements where pred is truthy.", min_arity=2, max_arity=2),
        _make_pure("reduce", _reduce, category="collections", signature="(reduce f [init] coll)", doc="Fold coll left using f.", min_arity=2, max_arity=3),
        _make_pure("sort", _sort, category="collections", signature="(sort coll)", doc="Return sorted copy of coll.", min_arity=1, max_arity=1),
        _make_pure("sort-by", _sort_by, category="collections", signature="(sort-by key-fn coll)", doc="Return copy sorted by (key-fn item).", min_arity=2, max_arity=2),
        _make_pure("group-by", _group_by, category="collections", signature="(group-by key-fn coll)", doc="Group elements into map by key-fn.", min_arity=2, max_arity=2),
        _make_pure("reverse", _reverse, category="collections", signature="(reverse coll)", doc="Reverse a list or string.", min_arity=1, max_arity=1),
        _make_pure("take", _take, category="collections", signature="(take n coll)", doc="Take first n elements.", min_arity=2, max_arity=2),
        _make_pure("drop", _drop, category="collections", signature="(drop n coll)", doc="Drop first n elements.", min_arity=2, max_arity=2),
        _make_pure("first", _first, category="collections", signature="(first coll)", doc="First element or nil.", min_arity=1, max_arity=1),
        _make_pure("last", _last, category="collections", signature="(last coll)", doc="Last element or nil.", min_arity=1, max_arity=1),
        _make_pure("rest", _rest, category="collections", signature="(rest coll)", doc="All elements after the first.", min_arity=1, max_arity=1),
        _make_pure("nth", _nth, category="collections", signature="(nth coll idx [default])", doc="Element at index.", min_arity=2, max_arity=3),
        _make_pure("concat", _concat, category="collections", signature="(concat list ...)", doc="Concatenate lists."),
        _make_pure("append", _append, category="collections", signature="(append coll item)", doc="Return new list with item appended.", min_arity=2, max_arity=2),
        _make_pure("flatten", _flatten, category="collections", signature="(flatten coll)", doc="Flatten one level of nested lists.", min_arity=1, max_arity=1),
        _make_pure("distinct", _distinct, category="collections", signature="(distinct coll)", doc="Deduplicate preserving order.", min_arity=1, max_arity=1),
        _make_pure("range", _range, category="collections", signature="(range [start] stop [step])", doc="Generate integer range.", min_arity=1, max_arity=3),
        _make_pure("zip", _zip, category="collections", signature="(zip list ...)", doc="Zip lists into list of tuples."),
        _make_pure("count", _count, category="collections", signature="(count coll)", doc="Length of list, map, or string.", min_arity=1, max_arity=1),
        _make_pure("contains?", _contains, category="collections", signature="(contains? coll val)", doc="Membership / key / substring check.", min_arity=2, max_arity=2),
        _make_pure("any?", _any, category="collections", signature="(any? pred coll)", doc="True if any element matches pred.", min_arity=2, max_arity=2),
        _make_pure("all?", _all, category="collections", signature="(all? pred coll)", doc="True if all elements match pred.", min_arity=2, max_arity=2),
    ):
        add_spec(spec)

    # --- Maps ---
    def _get(ctx: Any, span: SourceSpan | None, *args: Any) -> Any:
        default = args[2] if len(args) == 3 else None
        return _get_item(args[0], args[1], default, span)

    def _get_in(ctx: Any, span: SourceSpan | None, *args: Any) -> Any:
        cur = args[0]
        path = require_list(args[1], "get-in", span)
        default = args[2] if len(args) == 3 else None
        sentinel = object()
        for key in path:
            cur = _get_item(cur, key, sentinel, span)
            if cur is sentinel:
                return default
        return cur

    def _assoc(ctx: Any, span: SourceSpan | None, *args: Any) -> dict[Any, Any]:
        if (len(args) - 1) % 2 != 0:
            raise LispArityError(
                "'assoc' requires a map followed by key-value pairs.",
                span=span,
            )
        base = {} if args[0] is None else dict(require_dict(args[0], "assoc", span))
        for i in range(1, len(args), 2):
            base[normalize_key(args[i], span)] = args[i + 1]
        ctx.check_collection_size(len(base), span)
        return base

    def _dissoc(ctx: Any, span: SourceSpan | None, m: Any, *keys: Any) -> dict[Any, Any]:
        if m is None:
            return {}
        base = dict(require_dict(m, "dissoc", span))
        for k in keys:
            base.pop(normalize_key(k, span), None)
        return base

    def _merge(ctx: Any, span: SourceSpan | None, *maps: Any) -> dict[Any, Any]:
        out: dict[Any, Any] = {}
        for m in maps:
            if m is None:
                continue
            out.update(require_dict(m, "merge", span))
            ctx.check_collection_size(len(out), span)
        return out

    def _keys(ctx: Any, span: SourceSpan | None, m: Any) -> list[Any]:
        if m is None:
            return []
        return list(require_dict(m, "keys", span).keys())

    def _vals(ctx: Any, span: SourceSpan | None, m: Any) -> list[Any]:
        if m is None:
            return []
        return list(require_dict(m, "vals", span).values())

    def _entries(ctx: Any, span: SourceSpan | None, m: Any) -> list[list[Any]]:
        if m is None:
            return []
        return [[k, v] for k, v in require_dict(m, "entries", span).items()]

    def _select_keys(
        ctx: Any, span: SourceSpan | None, m: Any, key_list: Any
    ) -> dict[Any, Any]:
        src = {} if m is None else require_dict(m, "select-keys", span)
        ks = require_list(key_list, "select-keys", span)
        out: dict[Any, Any] = {}
        for k in ks:
            norm = normalize_key(k, span)
            if norm in src:
                out[norm] = src[norm]
        return out

    for spec in (
        _make_pure("get", _get, category="maps", signature="(get obj key [default])", doc="Lookup map key or list/string index.", min_arity=2, max_arity=3),
        _make_pure("get-in", _get_in, category="maps", signature="(get-in obj path-list [default])", doc="Nested lookup along key path.", min_arity=2, max_arity=3),
        _make_pure("assoc", _assoc, category="maps", signature="(assoc m k v ...)", doc="Return shallow copy with updated entries.", min_arity=3),
        _make_pure("dissoc", _dissoc, category="maps", signature="(dissoc m k ...)", doc="Return shallow copy without keys.", min_arity=1),
        _make_pure("merge", _merge, category="maps", signature="(merge m ...)", doc="Merge maps left-to-right (skipping nil)."),
        _make_pure("keys", _keys, category="maps", signature="(keys m)", doc="List of map keys.", min_arity=1, max_arity=1),
        _make_pure("vals", _vals, category="maps", signature="(vals m)", doc="List of map values.", min_arity=1, max_arity=1),
        _make_pure("entries", _entries, category="maps", signature="(entries m)", doc="List of [key val] pairs.", min_arity=1, max_arity=1),
        _make_pure("select-keys", _select_keys, category="maps", signature="(select-keys m key-list)", doc="Subset of map matching keys.", min_arity=2, max_arity=2),
    ):
        add_spec(spec)

    # --- Strings & JSON ---
    def _str(ctx: Any, span: SourceSpan | None, *args: Any) -> str:
        parts: list[str] = []
        total_bytes = 0
        for a in args:
            piece = format_lisp_str(a)
            total_bytes += len(piece.encode("utf-8"))
            ctx.check_output_bytes(total_bytes, span)
            parts.append(piece)
        return "".join(parts)

    def _join(ctx: Any, span: SourceSpan | None, sep: Any, coll: Any) -> str:
        s = require_str(sep, "join", span)
        items = require_list(coll, "join", span)
        sep_bytes = len(s.encode("utf-8"))
        parts: list[str] = []
        total_bytes = 0
        for idx, item in enumerate(items):
            ctx.charge_step(span)
            piece = format_lisp_str(item)
            total_bytes += len(piece.encode("utf-8")) + (sep_bytes if idx > 0 else 0)
            ctx.check_output_bytes(total_bytes, span)
            parts.append(piece)
        return s.join(parts)

    def _split(ctx: Any, span: SourceSpan | None, s: Any, sep: Any) -> list[str]:
        parts = require_str(s, "split", span).split(require_str(sep, "split", span))
        ctx.check_collection_size(len(parts), span)
        return parts

    def _lower(ctx: Any, span: SourceSpan | None, s: Any) -> str:
        return require_str(s, "lower", span).lower()

    def _upper(ctx: Any, span: SourceSpan | None, s: Any) -> str:
        return require_str(s, "upper", span).upper()

    def _trim(ctx: Any, span: SourceSpan | None, s: Any) -> str:
        return require_str(s, "trim", span).strip()

    def _replace(ctx: Any, span: SourceSpan | None, s: Any, old: Any, new: Any) -> str:
        src = require_str(s, "replace", span)
        old_s = require_str(old, "replace", span)
        new_s = require_str(new, "replace", span)
        # Bound worst-case expansion before allocating.
        if old_s == "":
            est_bytes = len(src.encode("utf-8")) + (len(src) + 1) * len(new_s.encode("utf-8"))
            ctx.check_output_bytes(est_bytes, span)
        elif len(new_s) > len(old_s):
            occurrences = src.count(old_s)
            est_bytes = len(src.encode("utf-8")) + occurrences * (
                len(new_s.encode("utf-8")) - len(old_s.encode("utf-8"))
            )
            ctx.check_output_bytes(est_bytes, span)
        out = src.replace(old_s, new_s)
        ctx.check_output_bytes(len(out.encode("utf-8")), span)
        return out

    def _starts_with(ctx: Any, span: SourceSpan | None, s: Any, prefix: Any) -> bool:
        return require_str(s, "starts-with?", span).startswith(require_str(prefix, "starts-with?", span))

    def _ends_with(ctx: Any, span: SourceSpan | None, s: Any, suffix: Any) -> bool:
        return require_str(s, "ends-with?", span).endswith(require_str(suffix, "ends-with?", span))

    def _includes(ctx: Any, span: SourceSpan | None, s: Any, sub: Any) -> bool:
        return require_str(sub, "includes?", span) in require_str(s, "includes?", span)

    def _parse_json(ctx: Any, span: SourceSpan | None, s: Any) -> Any:
        raw = require_str(s, "parse-json", span)
        ctx.check_output_bytes(len(raw.encode("utf-8")), span)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LispTypeError(f"Invalid JSON: {exc.msg}", span=span) from exc

    def _format_json(ctx: Any, span: SourceSpan | None, val: Any) -> str:
        try:
            out = json.dumps(val, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise LispTypeError(f"Value is not JSON-serializable: {exc}", span=span) from exc
        ctx.check_output_bytes(len(out.encode("utf-8")), span)
        return out

    for spec in (
        _make_pure("str", _str, category="strings", signature="(str x ...)", doc="Concatenate values as string."),
        _make_pure("join", _join, category="strings", signature="(join sep coll)", doc="Join list elements with separator.", min_arity=2, max_arity=2),
        _make_pure("split", _split, category="strings", signature="(split s sep)", doc="Split string by separator.", min_arity=2, max_arity=2),
        _make_pure("lower", _lower, category="strings", signature="(lower s)", doc="Lowercase string.", min_arity=1, max_arity=1),
        _make_pure("upper", _upper, category="strings", signature="(upper s)", doc="Uppercase string.", min_arity=1, max_arity=1),
        _make_pure("trim", _trim, category="strings", signature="(trim s)", doc="Strip leading/trailing whitespace.", min_arity=1, max_arity=1),
        _make_pure("replace", _replace, category="strings", signature="(replace s old new)", doc="Replace occurrences of old with new.", min_arity=3, max_arity=3),
        _make_pure("starts-with?", _starts_with, category="strings", signature="(starts-with? s prefix)", doc="True if s starts with prefix.", min_arity=2, max_arity=2),
        _make_pure("ends-with?", _ends_with, category="strings", signature="(ends-with? s suffix)", doc="True if s ends with suffix.", min_arity=2, max_arity=2),
        _make_pure("includes?", _includes, category="strings", signature="(includes? s sub)", doc="True if sub is inside s.", min_arity=2, max_arity=2),
        _make_pure("parse-json", _parse_json, category="strings", signature="(parse-json s)", doc="Parse JSON string into data.", min_arity=1, max_arity=1),
        _make_pure("format-json", _format_json, category="strings", signature="(format-json val)", doc="Serialize data to JSON string.", min_arity=1, max_arity=1),
    ):
        add_spec(spec)

    # --- Rules ---
    def _assert(ctx: Any, span: SourceSpan | None, *args: Any) -> bool:
        if is_truthy(args[0]):
            return True
        msg = format_lisp_str(args[1]) if len(args) == 2 else "Assertion failed."
        raise PlanAssertionError(msg, span=span)

    add_spec(
        _make_pure(
            "assert",
            _assert,
            category="rules",
            signature="(assert cond [message])",
            doc="Fail plan with AssertionError if cond is falsy.",
            min_arity=1,
            max_arity=2,
        )
    )

    return registry


# ---------------------------------------------------------------------------
# Safe read-only workspace tools
# ---------------------------------------------------------------------------


def _resolve_safe_path(root: Path, rel_path: Any) -> Path:
    if not isinstance(rel_path, str):
        raise LispTypeError(f"Workspace path must be a string, got '{type(rel_path).__name__}'.")
    if "\x00" in rel_path:
        raise PolicyViolationError("Workspace path contains null byte.")
    candidate = (root / rel_path).resolve()
    if not candidate.is_relative_to(root):
        raise PolicyViolationError(
            f"Path '{rel_path}' escapes workspace root.",
            hint="Use a relative path inside the workspace.",
        )
    return candidate


def _read_bounded_text(target: Path, rel_path: str, max_file_bytes: int) -> str:
    if not target.exists():
        raise ToolExecutionError(f"File not found: '{rel_path}'.")
    if not target.is_file():
        raise ToolExecutionError(f"Path is not a regular file: '{rel_path}'.")
    size = target.stat().st_size
    if size > max_file_bytes:
        raise BudgetExceededError(
            f"File '{rel_path}' ({size} bytes) exceeds max_file_bytes ({max_file_bytes})."
        )
    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolExecutionError(f"File '{rel_path}' is not valid UTF-8: {exc}") from exc


def register_workspace_tools(
    registry: ToolRegistry,
    workspace_root: Path,
    *,
    max_file_bytes: int = 262_144,
    max_files: int = 500,
) -> ToolRegistry:
    """Register sandboxed read-only workspace tools scoped to ``workspace_root``."""
    root = Path(workspace_root).resolve()

    def _list_files(pattern: str = "**/*") -> list[str]:
        if not isinstance(pattern, str):
            raise LispTypeError(
                f"'list-files' pattern must be a string, got '{type(pattern).__name__}'."
            )
        if "\x00" in pattern or pattern.startswith("/") or ".." in Path(pattern).parts:
            raise PolicyViolationError(
                f"Glob pattern '{pattern}' is not allowed outside workspace root."
            )
        results: list[str] = []
        for path in root.glob(pattern):
            if len(results) >= max_files:
                break
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(root) or not resolved.is_file():
                continue
            rel = resolved.relative_to(root)
            if any(part in _SKIP_DIRS for part in rel.parts):
                continue
            results.append(rel.as_posix())
        results.sort()
        return results

    def _read_text(rel_path: str) -> str:
        target = _resolve_safe_path(root, rel_path)
        return _read_bounded_text(target, rel_path, max_file_bytes)

    def _read_json(rel_path: str) -> Any:
        target = _resolve_safe_path(root, rel_path)
        raw = _read_bounded_text(target, rel_path, max_file_bytes)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ToolExecutionError(
                f"Invalid JSON in '{rel_path}': {exc.msg} (line {exc.lineno})."
            ) from exc

    registry.register_tool(
        "list-files",
        _list_files,
        effect=EffectTier.READ,
        category="workspace",
        signature="(list-files [pattern])",
        doc=f"List relative file paths in workspace (default '**/*', max {max_files}).",
        min_arity=0,
        max_arity=1,
    )
    registry.register_tool(
        "read-text",
        _read_text,
        effect=EffectTier.READ,
        category="workspace",
        signature="(read-text rel-path)",
        doc=f"Read a UTF-8 file inside the workspace (max {max_file_bytes} bytes).",
        min_arity=1,
        max_arity=1,
    )
    registry.register_tool(
        "read-json",
        _read_json,
        effect=EffectTier.READ,
        category="workspace",
        signature="(read-json rel-path)",
        doc=f"Read and parse a JSON file inside the workspace (max {max_file_bytes} bytes).",
        min_arity=1,
        max_arity=1,
    )
    return registry
