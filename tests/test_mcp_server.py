"""Integration tests for the FastMCP server via the in-process FastMCP Client."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from fastmcp import Client

from mcp_server import build_server


def _unwrap_result(call_result: Any) -> dict[str, Any]:
    if getattr(call_result, "data", None) is not None and isinstance(call_result.data, dict):
        return call_result.data
    structured = getattr(call_result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    for block in getattr(call_result, "content", []):
        text = getattr(block, "text", None)
        if text:
            return json.loads(text)
    raise AssertionError(f"Could not unwrap MCP tool result: {call_result!r}")


class TestMCPServer(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_tools_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.md").write_text("# Hello\nPyLisp", encoding="utf-8")
            (root / "items.json").write_text(
                json.dumps(
                    [
                        {"name": "alpha", "score": 0.4},
                        {"name": "beta", "score": 0.9},
                        {"name": "gamma", "score": 0.75},
                    ]
                ),
                encoding="utf-8",
            )
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "junk.pyc").write_bytes(b"\x00")

            server = build_server(workspace_root=root, allow_mutations=False)
            async with Client(server) as client:
                tools = await client.list_tools()
                tool_names = sorted(t.name for t in tools)
                self.assertEqual(tool_names, ["eval_plan", "list_primitives", "validate_plan"])

                prims = _unwrap_result(await client.call_tool("list_primitives", {"category": "workspace"}))
                self.assertEqual(sorted(p["name"] for p in prims["primitives"]), ["list-files", "read-json", "read-text"])

                valid = _unwrap_result(await client.call_tool("validate_plan", {"expr": "(list-files)"}))
                self.assertTrue(valid["valid"])
                self.assertEqual(valid["max_effect"], "read")

                invalid = _unwrap_result(await client.call_tool("validate_plan", {"expr": '(open "x")'}))
                self.assertFalse(invalid["valid"])
                self.assertEqual(invalid["errors"][0]["error_type"], "UndefinedSymbol")

                # Pure pipeline with context payload.
                ctx_res = _unwrap_result(
                    await client.call_tool(
                        "eval_plan",
                        {
                            "expr": "(->> (get context :nums) (filter (fn [n] (> n 2))) (sum))",
                            "context": {"nums": [1, 2, 3, 4, 5]},
                        },
                    )
                )
                self.assertTrue(ctx_res["ok"])
                self.assertEqual(ctx_res["result"], 12)

                # Multi-step workspace pipeline (list-files skips __pycache__).
                ws_plan = """
                (let [files (list-files)
                      top (->> (read-json "items.json")
                               (filter (fn [x] (>= (:score x) 0.7)))
                               (sort-by (fn [x] (- (:score x))))
                               (map :name))]
                  {:files files :top top})
                """
                ws_res = _unwrap_result(await client.call_tool("eval_plan", {"expr": ws_plan}))
                self.assertTrue(ws_res["ok"], ws_res)
                self.assertEqual(ws_res["result"]["files"], ["items.json", "notes.md"])
                self.assertEqual(ws_res["result"]["top"], ["beta", "gamma"])

                # Path traversal blocked.
                trav = _unwrap_result(
                    await client.call_tool("eval_plan", {"expr": '(read-text "../outside.txt")'})
                )
                self.assertFalse(trav["ok"])
                self.assertEqual(trav["error"]["error_type"], "PolicyError")

                # Structured syntax error.
                syn = _unwrap_result(await client.call_tool("eval_plan", {"expr": "(+ 1 2"}))
                self.assertFalse(syn["ok"])
                self.assertEqual(syn["error"]["error_type"], "SyntaxError")
                self.assertIn("line", syn["error"])


if __name__ == "__main__":
    unittest.main()
