"""FastMCP stdio server exposing the sandboxed PyLisp S-expression evaluator."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from pylisp import (
    BudgetConfig,
    EffectTier,
    ToolRegistry,
    eval_plan as _eval_plan,
    register_default_primitives,
    register_workspace_tools,
    validate_plan as _validate_plan,
)
from pylisp.errors import LispError
from pylisp.primitives import parse_effect_tier

_SERVER_INSTRUCTIONS = """\
PyLisp executes sandboxed Clojure/EDN-lite S-expression pipelines in a single turn.

Quick dialect guide:
- Literals: numbers, "strings", true/false, nil, :keywords, [vectors], {:key val} maps
- Special forms: quote, if, cond, and, or, let ([k v ...]), fn ([args] ...), lambda, define/def, do, ->, ->>
- Input payload: bind JSON data via `context` and read it with `(get context :items)` or `(-> context :items)`
- Read-only workspace tools: `(list-files [pattern])`, `(read-text rel-path)`, `(read-json rel-path)`
- Call `list_primitives` to browse all registered functions and `validate_plan` to dry-run policy/syntax checks.
"""


def _resolve_ceiling(allow_mutations: bool | None) -> frozenset[EffectTier]:
    if allow_mutations is None:
        env_val = os.environ.get("PYLISP_ALLOW_MUTATIONS", "").strip().lower()
        allow_mutations = env_val in ("1", "true", "yes")
    if allow_mutations:
        return frozenset(EffectTier)
    return frozenset({EffectTier.PURE, EffectTier.READ})


def _intersect_effects(
    requested: list[str] | None, ceiling: frozenset[EffectTier]
) -> frozenset[EffectTier]:
    if requested is None:
        return ceiling
    parsed = frozenset(parse_effect_tier(item) for item in requested)
    return parsed & ceiling


def build_server(
    workspace_root: Path | None = None,
    *,
    allow_mutations: bool | None = None,
) -> FastMCP:
    """Construct a FastMCP server bound to ``workspace_root``."""
    root = Path(workspace_root).resolve() if workspace_root is not None else Path.cwd().resolve()
    ceiling = _resolve_ceiling(allow_mutations)

    registry = register_default_primitives(ToolRegistry())
    register_workspace_tools(registry, root)

    server = FastMCP(name="pylisp", instructions=_SERVER_INSTRUCTIONS)

    @server.tool(
        description="List registered PyLisp primitives and domain tools with signatures and effect tiers.",
        annotations={"readOnlyHint": True},
    )
    def list_primitives(category: str | None = None) -> dict[str, Any]:
        items = registry.describe(category=category)
        categories = sorted({spec.category for spec in registry.values()})
        return {
            "categories": categories,
            "allowed_effects": sorted(e.value for e in ceiling),
            "count": len(items),
            "primitives": items,
        }

    @server.tool(
        description="Dry-run validate a PyLisp S-expression plan (syntax, symbols, arity, and effect policy) without executing it.",
        annotations={"readOnlyHint": True},
    )
    def validate_plan(
        expr: str,
        allow_effects: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            effective = _intersect_effects(allow_effects, ceiling)
        except LispError as err:
            return {
                "valid": False,
                "errors": [err.to_dict()],
                "referenced_symbols": [],
                "referenced_tools": [],
                "max_effect": EffectTier.PURE.value,
                "policy_allowed": False,
            }
        return _validate_plan(expr, registry, allowed_effects=effective).to_dict()

    @server.tool(
        description="Evaluate a sandboxed PyLisp S-expression pipeline and return structured JSON result or error.",
    )
    async def eval_plan(
        expr: str,
        context: dict[str, Any] | None = None,
        allow_effects: list[str] | None = None,
        max_steps: int = 10_000,
        max_depth: int = 48,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        try:
            effective = _intersect_effects(allow_effects, ceiling)
        except LispError as err:
            return {"ok": False, "error": err.to_dict()}

        clamped_steps = max(1, min(int(max_steps), 100_000))
        clamped_depth = max(1, min(int(max_depth), 64))
        clamped_timeout = max(0.05, min(float(timeout_s), 30.0))

        budget = BudgetConfig(
            max_steps=clamped_steps,
            max_depth=clamped_depth,
            timeout_s=clamped_timeout,
        )
        return await _eval_plan(
            expr,
            registry=registry,
            context=context,
            allowed_effects=effective,
            budget=budget,
        )

    return server


mcp = build_server()


if __name__ == "__main__":
    mcp.run(transport="stdio", show_banner=False)
