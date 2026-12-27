"""Security, policy gating, resource budget, and workspace isolation tests."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from pylisp import (
    BudgetConfig,
    EffectTier,
    ToolRegistry,
    eval_plan,
    eval_plan_sync,
    register_default_primitives,
    register_workspace_tools,
    validate_plan,
)


class TestSandbox(unittest.IsolatedAsyncioTestCase):
    def test_blocked_python_builtins(self) -> None:
        blocked = [
            '(eval "1+1")',
            '(exec "import os")',
            '(__import__ "os")',
            '(open "/etc/passwd")',
            '(getattr {} "__class__")',
            "(globals)",
            "(os.system \"echo hi\")",
        ]
        for expr in blocked:
            with self.subTest(expr=expr):
                v = validate_plan(expr)
                self.assertFalse(v.valid)
                self.assertEqual(v.errors[0]["error_type"], "UndefinedSymbol")
                r = eval_plan_sync(expr)
                self.assertFalse(r["ok"])
                self.assertEqual(r["error"]["error_type"], "UndefinedSymbol")

    def test_policy_blocks_value_position_and_higher_order(self) -> None:
        reg = register_default_primitives(ToolRegistry())
        calls: list[str] = []

        def write_note(msg: str) -> str:
            calls.append(f"write:{msg}")
            return "written"

        def nuke(target: str) -> str:
            calls.append(f"nuke:{target}")
            return "nuked"

        reg.register_tool("write-note", write_note, effect=EffectTier.WRITE, min_arity=1, max_arity=1)
        reg.register_tool("nuke", nuke, effect=EffectTier.DESTRUCTIVE, min_arity=1, max_arity=1)

        sneaky_plans = [
            '(nuke "db")',
            '(let [f nuke] (f "db"))',
            '(map nuke ["db"])',
            '(let [g write-note] (g "hi"))',
        ]
        for plan in sneaky_plans:
            with self.subTest(plan=plan):
                v = validate_plan(plan, reg)
                self.assertFalse(v.valid)
                self.assertFalse(v.policy_allowed)
                self.assertEqual(v.errors[0]["error_type"], "PolicyError")
                r = eval_plan_sync(plan, registry=reg)
                self.assertFalse(r["ok"])
                self.assertEqual(r["error"]["error_type"], "PolicyError")

        # Side-effecting tools must never have executed.
        self.assertEqual(calls, [])

        # Explicitly granting effect tiers permits execution.
        ok_write = eval_plan_sync(
            '(write-note "hello")',
            registry=reg,
            allowed_effects=(EffectTier.PURE, EffectTier.WRITE),
        )
        self.assertTrue(ok_write["ok"])
        self.assertEqual(ok_write["stats"]["max_effect"], "write")

        ok_nuke = eval_plan_sync(
            '(let [f nuke] (f "tmp"))',
            registry=reg,
            allowed_effects=(EffectTier.PURE, EffectTier.DESTRUCTIVE),
        )
        self.assertTrue(ok_nuke["ok"])
        self.assertEqual(calls, ["write:hello", "nuke:tmp"])

    def test_step_depth_collection_output_and_pow_budgets(self) -> None:
        # Step budget inside recursion.
        loop_plan = """
        (def spin (fn [n] (if (= n 0) 0 (spin (- n 1)))))
        (spin 500)
        """
        r_steps = eval_plan_sync(loop_plan, budget=BudgetConfig(max_steps=50, max_depth=500))
        self.assertFalse(r_steps["ok"])
        self.assertEqual(r_steps["error"]["error_type"], "BudgetExceeded")

        # Step budget inside map.
        r_map = eval_plan_sync(
            "(map (fn [x] x) (range 100))",
            budget=BudgetConfig(max_steps=40),
        )
        self.assertFalse(r_map["ok"])
        self.assertEqual(r_map["error"]["error_type"], "BudgetExceeded")

        # Depth budget.
        r_depth = eval_plan_sync(loop_plan, budget=BudgetConfig(max_steps=10_000, max_depth=20))
        self.assertFalse(r_depth["ok"])
        self.assertEqual(r_depth["error"]["error_type"], "BudgetExceeded")

        # Collection size bomb via range.
        r_range = eval_plan_sync(
            "(range 100000)",
            budget=BudgetConfig(max_collection_size=100),
        )
        self.assertFalse(r_range["ok"])
        self.assertEqual(r_range["error"]["error_type"], "BudgetExceeded")

        # Output size bomb via join.
        r_out = eval_plan_sync(
            '(join "," (map (fn [x] "0123456789") (range 20)))',
            budget=BudgetConfig(max_output_bytes=50),
        )
        self.assertFalse(r_out["ok"])
        self.assertEqual(r_out["error"]["error_type"], "BudgetExceeded")

        # pow exponent bomb.
        r_pow = eval_plan_sync("(pow 10 5000)")
        self.assertFalse(r_pow["ok"])
        self.assertEqual(r_pow["error"]["error_type"], "BudgetExceeded")

    async def test_timeout_budget(self) -> None:
        reg = register_default_primitives(ToolRegistry())

        async def slow_tool() -> str:
            await asyncio.sleep(1.0)
            return "late"

        reg.register_tool("slow-tool", slow_tool, effect=EffectTier.READ)
        res = await eval_plan(
            "(slow-tool)",
            registry=reg,
            budget=BudgetConfig(timeout_s=0.05),
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["error_type"], "BudgetExceeded")

    def test_workspace_path_traversal_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            root.mkdir()
            (root / "ok.txt").write_text("inside", encoding="utf-8")
            secret = Path(tmp) / "secret.txt"
            secret.write_text("top-secret", encoding="utf-8")

            reg = register_workspace_tools(register_default_primitives(ToolRegistry()), root)
            self.assertEqual(eval_plan_sync('(read-text "ok.txt")', registry=reg)["result"], "inside")

            rel_escape = eval_plan_sync('(read-text "../secret.txt")', registry=reg)
            self.assertFalse(rel_escape["ok"])
            self.assertEqual(rel_escape["error"]["error_type"], "PolicyError")

            abs_path = secret.resolve().as_posix()
            abs_escape = eval_plan_sync(f'(read-text "{abs_path}")', registry=reg)
            self.assertFalse(abs_escape["ok"])
            self.assertEqual(abs_escape["error"]["error_type"], "PolicyError")

            glob_escape = eval_plan_sync('(list-files "../*")', registry=reg)
            self.assertFalse(glob_escape["ok"])
            self.assertEqual(glob_escape["error"]["error_type"], "PolicyError")


if __name__ == "__main__":
    unittest.main()
