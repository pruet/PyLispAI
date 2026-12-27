"""Async sandboxed S-expression evaluator, static validator, and budget tracker."""

from __future__ import annotations

import asyncio
import copy
import difflib
import inspect
import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from .errors import (
    BudgetExceededError,
    LispArityError,
    LispError,
    LispSyntaxError,
    LispTypeError,
    PolicyViolationError,
    SourceSpan,
    ToolExecutionError,
    UndefinedSymbolError,
    extract_snippet,
)
from .parser import ASTNode, Keyword, SAtom, SList, SMap, SVector, Symbol, parse_and_expand
from .primitives import (
    EFFECT_RANK,
    SPECIAL_FORMS,
    EffectTier,
    ToolRegistry,
    ToolSpec,
    is_truthy,
    normalize_key,
    parse_effect_tier,
    register_default_primitives,
)

DEFAULT_ALLOWED_EFFECTS: frozenset[EffectTier] = frozenset(
    {EffectTier.PURE, EffectTier.READ}
)


@dataclass(frozen=True)
class BudgetConfig:
    """Hard resource limits enforced per plan evaluation."""

    max_steps: int = 10_000
    max_depth: int = 48
    timeout_s: float = 5.0
    max_collection_size: int = 10_000
    max_output_bytes: int = 262_144


class Env:
    """Lexical scope frame."""

    def __init__(
        self,
        bindings: dict[str, Any] | None = None,
        parent: Env | None = None,
    ) -> None:
        self.bindings: dict[str, Any] = dict(bindings) if bindings else {}
        self.parent = parent

    def get(self, name: str) -> tuple[bool, Any]:
        cur: Env | None = self
        while cur is not None:
            if name in cur.bindings:
                return True, cur.bindings[name]
            cur = cur.parent
        return False, None

    def set_local(self, name: str, value: Any) -> None:
        self.bindings[name] = value


@dataclass(frozen=True)
class Closure:
    """User-defined lexical closure created by ``fn`` / ``lambda``."""

    params: tuple[str, ...]
    rest_param: str | None
    body: tuple[ASTNode, ...]
    env: Env
    span: SourceSpan | None = None


@dataclass
class ValidationResult:
    """Static analysis report produced by ``validate_plan``."""

    valid: bool
    errors: list[dict[str, Any]] = field(default_factory=list)
    referenced_symbols: list[str] = field(default_factory=list)
    referenced_tools: list[dict[str, str]] = field(default_factory=list)
    max_effect: str = EffectTier.PURE.value
    policy_allowed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "referenced_symbols": self.referenced_symbols,
            "referenced_tools": self.referenced_tools,
            "max_effect": self.max_effect,
            "policy_allowed": self.policy_allowed,
        }


def _default_registry() -> ToolRegistry:
    return register_default_primitives(ToolRegistry())


def _normalize_effects(effects: Iterable[EffectTier | str]) -> frozenset[EffectTier]:
    return frozenset(parse_effect_tier(e) for e in effects)


def _parse_params(
    params_node: ASTNode, source: str
) -> tuple[tuple[str, ...], str | None]:
    if not isinstance(params_node, (SVector, SList)):
        raise LispSyntaxError(
            "Parameter list must be a vector [...] or list (...).",
            span=params_node.span,
            snippet=extract_snippet(source, params_node.span),
        )
    params: list[str] = []
    rest_param: str | None = None
    seen: set[str] = set()
    i = 0
    items = params_node.items
    while i < len(items):
        item = items[i]
        if not isinstance(item, SAtom) or not isinstance(item.value, Symbol):
            raise LispSyntaxError(
                "Function parameters must be symbols.",
                span=item.span,
                snippet=extract_snippet(source, item.span),
            )
        name = item.value.name
        if name == "&":
            if i + 1 >= len(items) or i + 2 != len(items):
                raise LispSyntaxError(
                    "Variadic '&' must be followed by exactly one rest parameter symbol.",
                    span=item.span,
                    snippet=extract_snippet(source, item.span),
                )
            rest_node = items[i + 1]
            if not isinstance(rest_node, SAtom) or not isinstance(rest_node.value, Symbol):
                raise LispSyntaxError(
                    "Rest parameter after '&' must be a symbol.",
                    span=rest_node.span,
                    snippet=extract_snippet(source, rest_node.span),
                )
            rname = rest_node.value.name
            if rname in seen or rname == "&":
                raise LispSyntaxError(
                    f"Duplicate or invalid rest parameter '{rname}'.",
                    span=rest_node.span,
                    snippet=extract_snippet(source, rest_node.span),
                )
            if rname in SPECIAL_FORMS:
                raise LispSyntaxError(
                    f"Parameter name '{rname}' cannot shadow a special form.",
                    span=rest_node.span,
                    snippet=extract_snippet(source, rest_node.span),
                )
            rest_param = rname
            break
        if name in seen:
            raise LispSyntaxError(
                f"Duplicate parameter name '{name}'.",
                span=item.span,
                snippet=extract_snippet(source, item.span),
            )
        if name in SPECIAL_FORMS:
            raise LispSyntaxError(
                f"Parameter name '{name}' cannot shadow a special form.",
                span=item.span,
                snippet=extract_snippet(source, item.span),
            )
        seen.add(name)
        params.append(name)
        i += 1
    return tuple(params), rest_param


def _parse_let_bindings(
    bindings_node: ASTNode, source: str
) -> list[tuple[str, ASTNode, SourceSpan | None]]:
    pairs: list[tuple[str, ASTNode, SourceSpan | None]] = []
    if isinstance(bindings_node, SVector):
        if len(bindings_node.items) % 2 != 0:
            raise LispSyntaxError(
                "Clojure-style 'let' vector must have an even number of forms.",
                span=bindings_node.span,
                snippet=extract_snippet(source, bindings_node.span),
                hint="Use (let [x 1 y 2] (+ x y)).",
            )
        for i in range(0, len(bindings_node.items), 2):
            sym_node, val_node = bindings_node.items[i], bindings_node.items[i + 1]
            if not isinstance(sym_node, SAtom) or not isinstance(sym_node.value, Symbol):
                raise LispSyntaxError(
                    "'let' binding target must be a symbol.",
                    span=sym_node.span,
                    snippet=extract_snippet(source, sym_node.span),
                )
            if sym_node.value.name in SPECIAL_FORMS:
                raise LispSyntaxError(
                    f"'let' binding '{sym_node.value.name}' cannot shadow a special form.",
                    span=sym_node.span,
                    snippet=extract_snippet(source, sym_node.span),
                )
            pairs.append((sym_node.value.name, val_node, sym_node.span))
        return pairs

    if isinstance(bindings_node, SList):
        for entry in bindings_node.items:
            if not isinstance(entry, SList) or len(entry.items) != 2:
                raise LispSyntaxError(
                    "Scheme-style 'let' entries must be (symbol value) pairs.",
                    span=entry.span,
                    snippet=extract_snippet(source, entry.span),
                    hint="Use (let ((x 1) (y 2)) (+ x y)).",
                )
            sym_node, val_node = entry.items
            if not isinstance(sym_node, SAtom) or not isinstance(sym_node.value, Symbol):
                raise LispSyntaxError(
                    "'let' binding target must be a symbol.",
                    span=sym_node.span,
                    snippet=extract_snippet(source, sym_node.span),
                )
            if sym_node.value.name in SPECIAL_FORMS:
                raise LispSyntaxError(
                    f"'let' binding '{sym_node.value.name}' cannot shadow a special form.",
                    span=sym_node.span,
                    snippet=extract_snippet(source, sym_node.span),
                )
            pairs.append((sym_node.value.name, val_node, sym_node.span))
        return pairs

    raise LispSyntaxError(
        "'let' bindings must be a vector [...] or list ((...) ...).",
        span=bindings_node.span,
        snippet=extract_snippet(source, bindings_node.span),
    )


def validate_plan(
    expr: str,
    registry: ToolRegistry | None = None,
    *,
    allowed_effects: Iterable[EffectTier | str] = DEFAULT_ALLOWED_EFFECTS,
    extra_symbols: Iterable[str] = (),
) -> ValidationResult:
    """Statically parse, expand, scope-check, arity-check, and policy-check a plan."""
    reg = registry if registry is not None else _default_registry()
    try:
        allowed = _normalize_effects(allowed_effects)
    except LispError as err:
        return ValidationResult(valid=False, errors=[err.to_dict()], policy_allowed=False)

    try:
        ast = parse_and_expand(expr)
    except LispError as err:
        return ValidationResult(valid=False, errors=[err.with_source(expr).to_dict()])

    errors: list[dict[str, Any]] = []
    ref_symbols: list[str] = []
    ref_symbols_seen: set[str] = set()
    ref_tools: list[dict[str, str]] = []
    ref_tools_seen: set[str] = set()
    max_effect = EffectTier.PURE
    policy_allowed = True
    known_candidates = sorted(set(reg.names()) | SPECIAL_FORMS | {"context", *extra_symbols})

    def record_error(err: LispError) -> None:
        errors.append(err.with_source(expr).to_dict())

    def in_scope(name: str, scopes: list[set[str]]) -> bool:
        return any(name in scope for scope in reversed(scopes))

    def check_symbol(name: str, span: SourceSpan | None, scopes: list[set[str]]) -> None:
        nonlocal max_effect, policy_allowed
        if in_scope(name, scopes):
            return
        if name in SPECIAL_FORMS:
            record_error(
                LispSyntaxError(
                    f"Special form '{name}' cannot be used as a value.",
                    span=span,
                )
            )
            return
        spec = reg.get(name)
        if spec is None:
            close = difflib.get_close_matches(name, known_candidates, n=3, cutoff=0.6)
            hint = f"Did you mean: {', '.join(close)}?" if close else None
            record_error(
                UndefinedSymbolError(
                    f"Undefined or disallowed symbol '{name}'.",
                    span=span,
                    hint=hint,
                )
            )
            return

        if name not in ref_symbols_seen:
            ref_symbols_seen.add(name)
            ref_symbols.append(name)
        if EFFECT_RANK[spec.effect] > EFFECT_RANK[max_effect]:
            max_effect = spec.effect
        if spec.effect != EffectTier.PURE and name not in ref_tools_seen:
            ref_tools_seen.add(name)
            ref_tools.append(
                {"name": spec.name, "effect": spec.effect.value, "category": spec.category}
            )
        if spec.effect not in allowed:
            policy_allowed = False
            record_error(
                PolicyViolationError(
                    f"Symbol '{name}' requires effect tier '{spec.effect.value}', which is not permitted.",
                    span=span,
                    hint=f"Allowed tiers: {', '.join(sorted(e.value for e in allowed))}.",
                )
            )

    def walk(node: ASTNode, scopes: list[set[str]]) -> None:
        if isinstance(node, SAtom):
            if isinstance(node.value, Symbol):
                check_symbol(node.value.name, node.span, scopes)
            return
        if isinstance(node, SVector):
            for item in node.items:
                walk(item, scopes)
            return
        if isinstance(node, SMap):
            for k, v in node.pairs:
                walk(k, scopes)
                walk(v, scopes)
            return

        # SList
        if not node.items:
            return
        head = node.items[0]
        args = node.items[1:]

        if isinstance(head, SAtom) and isinstance(head.value, Symbol):
            form = head.value.name
            if form == "quote":
                if len(args) != 1:
                    record_error(
                        LispArityError(
                            f"'quote' expects 1 argument, got {len(args)}.",
                            span=node.span,
                        )
                    )
                return
            if form == "if":
                if len(args) not in (2, 3):
                    record_error(
                        LispArityError(
                            f"'if' expects 2 or 3 arguments, got {len(args)}.",
                            span=node.span,
                        )
                    )
                    return
                for a in args:
                    walk(a, scopes)
                return
            if form == "cond":
                if len(args) < 2 or len(args) % 2 != 0:
                    record_error(
                        LispArityError(
                            f"'cond' expects an even number of test/result forms (>= 2), got {len(args)}.",
                            span=node.span,
                        )
                    )
                    return
                for a in args:
                    walk(a, scopes)
                return
            if form in ("and", "or", "do"):
                for a in args:
                    walk(a, scopes)
                return
            if form in ("define", "def"):
                if len(args) != 2:
                    record_error(
                        LispArityError(
                            f"'{form}' expects 2 arguments, got {len(args)}.",
                            span=node.span,
                        )
                    )
                    return
                target, val_node = args
                if not isinstance(target, SAtom) or not isinstance(target.value, Symbol):
                    record_error(
                        LispSyntaxError(
                            f"'{form}' target must be a symbol.",
                            span=target.span,
                        )
                    )
                    return
                if target.value.name in SPECIAL_FORMS:
                    record_error(
                        LispSyntaxError(
                            f"'{form}' cannot shadow special form '{target.value.name}'.",
                            span=target.span,
                        )
                    )
                    return
                # Add before walking value so self-recursive functions validate cleanly.
                scopes[-1].add(target.value.name)
                walk(val_node, scopes)
                return
            if form == "let":
                if len(args) < 2:
                    record_error(
                        LispArityError(
                            "'let' expects bindings and at least 1 body expression.",
                            span=node.span,
                        )
                    )
                    return
                try:
                    pairs = _parse_let_bindings(args[0], expr)
                except LispError as err:
                    record_error(err)
                    return
                child_scope: set[str] = set()
                scopes.append(child_scope)
                for bname, bval, _ in pairs:
                    walk(bval, scopes)
                    child_scope.add(bname)
                for body_expr in args[1:]:
                    walk(body_expr, scopes)
                scopes.pop()
                return
            if form in ("fn", "lambda"):
                if len(args) < 2:
                    record_error(
                        LispArityError(
                            f"'{form}' expects a parameter list and at least 1 body expression.",
                            span=node.span,
                        )
                    )
                    return
                try:
                    params, rest_param = _parse_params(args[0], expr)
                except LispError as err:
                    record_error(err)
                    return
                fn_scope = set(params)
                if rest_param is not None:
                    fn_scope.add(rest_param)
                scopes.append(fn_scope)
                for body_expr in args[1:]:
                    walk(body_expr, scopes)
                scopes.pop()
                return

            # Ordinary call with symbol head: check symbol + static arity if registry tool.
            check_symbol(form, head.span, scopes)
            if not in_scope(form, scopes):
                spec = reg.get(form)
                if spec is not None:
                    argc = len(args)
                    if argc < spec.min_arity:
                        record_error(
                            LispArityError(
                                f"'{form}' expects at least {spec.min_arity} argument(s), got {argc}.",
                                span=node.span,
                                hint=f"Signature: {spec.signature}" if spec.signature else None,
                            )
                        )
                    elif spec.max_arity is not None and argc > spec.max_arity:
                        record_error(
                            LispArityError(
                                f"'{form}' expects at most {spec.max_arity} argument(s), got {argc}.",
                                span=node.span,
                                hint=f"Signature: {spec.signature}" if spec.signature else None,
                            )
                        )
            for a in args:
                walk(a, scopes)
            return

        # Non-symbol callable head (e.g., keyword or nested expression).
        walk(head, scopes)
        for a in args:
            walk(a, scopes)

    initial_scope = {"context", *extra_symbols}
    walk(ast, [initial_scope])

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        referenced_symbols=ref_symbols,
        referenced_tools=ref_tools,
        max_effect=max_effect.value,
        policy_allowed=policy_allowed,
    )


def _to_jsonable(val: Any, budget: BudgetConfig, _depth: int = 0) -> Any:
    if _depth > budget.max_depth + 16:
        raise BudgetExceededError("Result nesting depth exceeds safety limit.")
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, Keyword):
        return f":{val.name}"
    if isinstance(val, Symbol):
        return val.name
    if isinstance(val, Closure):
        return "<fn>"
    if isinstance(val, ToolSpec):
        return f"<tool:{val.name}>"
    if isinstance(val, (list, tuple)):
        if len(val) > budget.max_collection_size:
            raise BudgetExceededError(
                f"Output list length ({len(val)}) exceeds max_collection_size ({budget.max_collection_size})."
            )
        return [_to_jsonable(x, budget, _depth + 1) for x in val]
    if isinstance(val, dict):
        if len(val) > budget.max_collection_size:
            raise BudgetExceededError(
                f"Output map size ({len(val)}) exceeds max_collection_size ({budget.max_collection_size})."
            )
        out: dict[str, Any] = {}
        for k, v in val.items():
            key = f":{k.name}" if isinstance(k, Keyword) else str(k)
            out[key] = _to_jsonable(v, budget, _depth + 1)
        return out
    return str(val)


class EvalContext:
    """Per-evaluation runtime state (steps, depth, effect tracking, budgets)."""

    def __init__(
        self,
        evaluator: Evaluator,
        source: str,
    ) -> None:
        self.evaluator = evaluator
        self.budget = evaluator.budget
        self.allowed_effects = evaluator.allowed_effects
        self.source = source
        self.steps = 0
        self.depth = 0
        self.max_depth_reached = 0
        self.max_effect = EffectTier.PURE

    def charge_step(self, span: SourceSpan | None = None) -> None:
        self.steps += 1
        if self.steps > self.budget.max_steps:
            raise BudgetExceededError(
                f"Execution exceeded max_steps ({self.budget.max_steps}).",
                span=span,
                snippet=extract_snippet(self.source, span),
            )

    def check_collection_size(self, size: int, span: SourceSpan | None = None) -> None:
        if size > self.budget.max_collection_size:
            raise BudgetExceededError(
                f"Collection size ({size}) exceeds max_collection_size ({self.budget.max_collection_size}).",
                span=span,
                snippet=extract_snippet(self.source, span),
            )

    def check_output_bytes(self, nbytes: int, span: SourceSpan | None = None) -> None:
        if nbytes > self.budget.max_output_bytes:
            raise BudgetExceededError(
                f"Output size ({nbytes} bytes) exceeds max_output_bytes ({self.budget.max_output_bytes}).",
                span=span,
                snippet=extract_snippet(self.source, span),
            )

    def _enter_depth(self, span: SourceSpan | None) -> None:
        self.depth += 1
        if self.depth > self.max_depth_reached:
            self.max_depth_reached = self.depth
        if self.depth > self.budget.max_depth:
            raise BudgetExceededError(
                f"Maximum evaluation depth ({self.budget.max_depth}) exceeded.",
                span=span,
                snippet=extract_snippet(self.source, span),
            )

    def _exit_depth(self) -> None:
        self.depth -= 1

    async def eval_node(self, node: ASTNode, env: Env) -> Any:
        self.charge_step(node.span)
        self._enter_depth(node.span)
        try:
            if isinstance(node, SAtom):
                if isinstance(node.value, Symbol):
                    found, val = env.get(node.value.name)
                    if not found:
                        raise UndefinedSymbolError(
                            f"Undefined or disallowed symbol '{node.value.name}'.",
                            span=node.span,
                            snippet=extract_snippet(self.source, node.span),
                        )
                    return val
                return node.value

            if isinstance(node, SVector):
                self.check_collection_size(len(node.items), node.span)
                return [await self.eval_node(item, env) for item in node.items]

            if isinstance(node, SMap):
                self.check_collection_size(len(node.pairs), node.span)
                out: dict[Any, Any] = {}
                for k_node, v_node in node.pairs:
                    k = normalize_key(await self.eval_node(k_node, env), k_node.span)
                    v = await self.eval_node(v_node, env)
                    out[k] = v
                return out

            # SList
            if not node.items:
                return []

            head = node.items[0]
            args = node.items[1:]
            if isinstance(head, SAtom) and isinstance(head.value, Symbol):
                form = head.value.name
                if form == "quote":
                    return _ast_to_data(args[0])
                if form == "if":
                    cond = await self.eval_node(args[0], env)
                    if is_truthy(cond):
                        return await self.eval_node(args[1], env)
                    if len(args) == 3:
                        return await self.eval_node(args[2], env)
                    return None
                if form == "cond":
                    for i in range(0, len(args), 2):
                        if is_truthy(await self.eval_node(args[i], env)):
                            return await self.eval_node(args[i + 1], env)
                    return None
                if form == "and":
                    result: Any = True
                    for a in args:
                        result = await self.eval_node(a, env)
                        if not is_truthy(result):
                            return result
                    return result
                if form == "or":
                    result = False
                    for a in args:
                        result = await self.eval_node(a, env)
                        if is_truthy(result):
                            return result
                    return result
                if form == "do":
                    result = None
                    for a in args:
                        result = await self.eval_node(a, env)
                    return result
                if form in ("define", "def"):
                    target = args[0]
                    assert isinstance(target, SAtom) and isinstance(target.value, Symbol)
                    val = await self.eval_node(args[1], env)
                    env.set_local(target.value.name, val)
                    return val
                if form == "let":
                    pairs = _parse_let_bindings(args[0], self.source)
                    child = Env(parent=env)
                    for bname, bval_node, _ in pairs:
                        child.set_local(bname, await self.eval_node(bval_node, child))
                    result = None
                    for body_expr in args[1:]:
                        result = await self.eval_node(body_expr, child)
                    return result
                if form in ("fn", "lambda"):
                    params, rest_param = _parse_params(args[0], self.source)
                    return Closure(
                        params=params,
                        rest_param=rest_param,
                        body=tuple(args[1:]),
                        env=env,
                        span=node.span,
                    )

            fn = await self.eval_node(head, env)
            eval_args = [await self.eval_node(a, env) for a in args]
            return await self.apply(fn, eval_args, node.span)
        finally:
            self._exit_depth()

    async def apply(
        self, fn: Any, args: list[Any], span: SourceSpan | None = None
    ) -> Any:
        if isinstance(fn, Closure):
            self._enter_depth(span)
            try:
                expected = len(fn.params)
                if fn.rest_param is None:
                    if len(args) != expected:
                        raise LispArityError(
                            f"Function expected {expected} argument(s), got {len(args)}.",
                            span=span,
                            snippet=extract_snippet(self.source, span),
                        )
                    bindings = dict(zip(fn.params, args))
                else:
                    if len(args) < expected:
                        raise LispArityError(
                            f"Function expected at least {expected} argument(s), got {len(args)}.",
                            span=span,
                            snippet=extract_snippet(self.source, span),
                        )
                    bindings = dict(zip(fn.params, args[:expected]))
                    bindings[fn.rest_param] = list(args[expected:])
                call_env = Env(bindings=bindings, parent=fn.env)
                result: Any = None
                for body_expr in fn.body:
                    result = await self.eval_node(body_expr, call_env)
                return result
            finally:
                self._exit_depth()

        if isinstance(fn, ToolSpec):
            # Defense-in-depth runtime capability check.
            if fn.effect not in self.allowed_effects:
                raise PolicyViolationError(
                    f"Tool '{fn.name}' requires effect tier '{fn.effect.value}', which is not permitted.",
                    span=span,
                    snippet=extract_snippet(self.source, span),
                )
            argc = len(args)
            if argc < fn.min_arity:
                raise LispArityError(
                    f"'{fn.name}' expects at least {fn.min_arity} argument(s), got {argc}.",
                    span=span,
                    snippet=extract_snippet(self.source, span),
                )
            if fn.max_arity is not None and argc > fn.max_arity:
                raise LispArityError(
                    f"'{fn.name}' expects at most {fn.max_arity} argument(s), got {argc}.",
                    span=span,
                    snippet=extract_snippet(self.source, span),
                )
            if EFFECT_RANK[fn.effect] > EFFECT_RANK[self.max_effect]:
                self.max_effect = fn.effect

            try:
                res = fn.fn(self, span, *args) if fn.needs_ctx else fn.fn(*args)
                if inspect.isawaitable(res):
                    res = await res
                return res
            except LispError as err:
                if err.span is None and span is not None:
                    err.span = span
                raise err.with_source(self.source)
            except Exception as exc:
                raise ToolExecutionError(
                    f"Tool '{fn.name}' failed: {exc}",
                    span=span,
                    snippet=extract_snippet(self.source, span),
                ) from exc

        if isinstance(fn, Keyword):
            if len(args) not in (1, 2):
                raise LispArityError(
                    f"Keyword ':{fn.name}' expects 1 or 2 arguments (map [default]), got {len(args)}.",
                    span=span,
                    snippet=extract_snippet(self.source, span),
                )
            default = args[1] if len(args) == 2 else None
            target = args[0]
            if isinstance(target, dict):
                return target.get(fn.name, default)
            return default

        raise LispTypeError(
            f"Value of type '{type(fn).__name__}' is not callable.",
            span=span,
            snippet=extract_snippet(self.source, span),
        )


def _ast_to_data(node: ASTNode) -> Any:
    if isinstance(node, SAtom):
        return node.value
    if isinstance(node, (SList, SVector)):
        return [_ast_to_data(item) for item in node.items]
    return {
        normalize_key(_ast_to_data(k), k.span): _ast_to_data(v)
        for k, v in node.pairs
    }


class Evaluator:
    """Stateless, concurrency-safe async S-expression evaluator."""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        *,
        budget: BudgetConfig | None = None,
        allowed_effects: Iterable[EffectTier | str] = DEFAULT_ALLOWED_EFFECTS,
    ) -> None:
        self.registry = registry if registry is not None else _default_registry()
        self.budget = budget if budget is not None else BudgetConfig()
        self.allowed_effects = _normalize_effects(allowed_effects)

    async def eval_expr(
        self,
        expr: str,
        *,
        context: dict[str, Any] | None = None,
        extra_env: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Parse, statically validate, and evaluate ``expr``; raises ``LispError`` on failure."""
        started = time.perf_counter()
        ast = parse_and_expand(expr)

        extra_keys = tuple(extra_env.keys()) if extra_env else ()
        validation = validate_plan(
            expr,
            self.registry,
            allowed_effects=self.allowed_effects,
            extra_symbols=extra_keys,
        )
        if not validation.valid:
            first = validation.errors[0]
            err_type = first.get("error_type", "LispError")
            err_cls = {
                "SyntaxError": LispSyntaxError,
                "UndefinedSymbol": UndefinedSymbolError,
                "ArityError": LispArityError,
                "TypeError": LispTypeError,
                "PolicyError": PolicyViolationError,
            }.get(err_type, LispError)
            span = None
            if "line" in first and "col" in first:
                span = SourceSpan(first["line"], first["col"], 0, 0)
            raise err_cls(
                first["message"],
                span=span,
                snippet=first.get("snippet"),
                hint=first.get("hint"),
            )

        root_bindings: dict[str, Any] = {
            spec.name: spec for spec in self.registry.values()
        }
        root_env = Env(bindings=root_bindings)
        plan_bindings: dict[str, Any] = {
            "context": copy.deepcopy(context) if context is not None else {}
        }
        if extra_env:
            plan_bindings.update(extra_env)
        plan_env = Env(bindings=plan_bindings, parent=root_env)

        ctx = EvalContext(self, expr)
        try:
            raw_result = await asyncio.wait_for(
                ctx.eval_node(ast, plan_env),
                timeout=self.budget.timeout_s,
            )
        except asyncio.TimeoutError as exc:
            raise BudgetExceededError(
                f"Evaluation timed out after {self.budget.timeout_s}s."
            ) from exc

        jsonable = _to_jsonable(raw_result, self.budget)
        try:
            encoded = json.dumps(jsonable, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            )
        except (TypeError, ValueError) as exc:
            raise LispTypeError(f"Plan result is not JSON-serializable: {exc}") from exc
        ctx.check_output_bytes(len(encoded))

        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        return {
            "ok": True,
            "result": jsonable,
            "stats": {
                "steps": ctx.steps,
                "max_depth_reached": ctx.max_depth_reached,
                "elapsed_ms": elapsed_ms,
                "max_effect": ctx.max_effect.value,
            },
        }


async def eval_plan(
    expr: str,
    *,
    registry: ToolRegistry | None = None,
    context: dict[str, Any] | None = None,
    allowed_effects: Iterable[EffectTier | str] = DEFAULT_ALLOWED_EFFECTS,
    budget: BudgetConfig | None = None,
    extra_env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a plan and return a structured ``{ok: bool, ...}`` envelope."""
    try:
        evaluator = Evaluator(
            registry=registry,
            budget=budget,
            allowed_effects=allowed_effects,
        )
        return await evaluator.eval_expr(expr, context=context, extra_env=extra_env)
    except LispError as err:
        return {"ok": False, "error": err.with_source(expr).to_dict()}


def eval_plan_sync(
    expr: str,
    *,
    registry: ToolRegistry | None = None,
    context: dict[str, Any] | None = None,
    allowed_effects: Iterable[EffectTier | str] = DEFAULT_ALLOWED_EFFECTS,
    budget: BudgetConfig | None = None,
    extra_env: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synchronous convenience wrapper around ``eval_plan``."""
    return asyncio.run(
        eval_plan(
            expr,
            registry=registry,
            context=context,
            allowed_effects=allowed_effects,
            budget=budget,
            extra_env=extra_env,
        )
    )
