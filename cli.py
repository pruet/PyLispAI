"""Standalone CLI runner and REPL for testing PyLisp S-expression plans."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pylisp import (
    BudgetConfig,
    ToolRegistry,
    eval_plan_sync,
    register_default_primitives,
    register_workspace_tools,
    validate_plan,
)


def _load_context(raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    candidate = Path(raw)
    if candidate.exists() and candidate.is_file():
        data = json.loads(candidate.read_text(encoding="utf-8"))
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("--context must decode to a JSON object.")
    return data


def _build_registry(workspace: Path) -> ToolRegistry:
    reg = register_default_primitives(ToolRegistry())
    return register_workspace_tools(reg, workspace.resolve())


def _run_once(
    expr: str,
    registry: ToolRegistry,
    context: dict[str, Any] | None,
    budget: BudgetConfig,
    dry_run: bool,
) -> int:
    if dry_run:
        res = validate_plan(expr, registry).to_dict()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["valid"] else 1
    res = eval_plan_sync(expr, registry=registry, context=context, budget=budget)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res["ok"] else 1


def _run_repl(
    registry: ToolRegistry,
    context: dict[str, Any] | None,
    budget: BudgetConfig,
    dry_run: bool,
) -> int:
    print("PyLisp REPL (Ctrl+C or 'exit' / 'quit' to leave)")
    while True:
        try:
            line = input("pylisp> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ("exit", "quit", ":q"):
            return 0
        _run_once(line, registry, context, budget, dry_run)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run or validate a sandboxed PyLisp S-expression plan."
    )
    parser.add_argument("expr", nargs="?", help="S-expression plan string.")
    parser.add_argument("--file", type=Path, help="Read S-expression plan from file.")
    parser.add_argument(
        "--context",
        help="JSON object string or path to a JSON file bound to `context`.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Dry-run validate without executing.",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Workspace root for read-only workspace tools (default: CWD).",
    )
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--max-depth", type=int, default=48)
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args(argv)

    if args.expr is not None and args.file is not None:
        parser.error("Provide either positional expr or --file, not both.")

    try:
        context = _load_context(args.context)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": {"error_type": "ContextError", "message": str(exc)}}, indent=2))
        return 1

    registry = _build_registry(args.workspace)
    budget = BudgetConfig(
        max_steps=args.max_steps,
        max_depth=args.max_depth,
        timeout_s=args.timeout,
    )

    if args.file is not None:
        expr = args.file.read_text(encoding="utf-8")
        return _run_once(expr, registry, context, budget, args.validate)
    if args.expr is not None:
        return _run_once(args.expr, registry, context, budget, args.validate)
    return _run_repl(registry, context, budget, args.validate)


if __name__ == "__main__":
    sys.exit(main())
