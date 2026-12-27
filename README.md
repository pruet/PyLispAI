# PyLispAI

**A Python + sandboxed Lisp/S-expression hybrid LLM agent system built for the Google Antigravity CLI (`agy`).**

PyLispAI splits an AI agent into two layers: a **Python outer harness** that deals with the messy real world (LLM, `agy`/MCP, files, HTTP, auth, policy) and a **tiny sandboxed Lisp/S-expression inner core** that executes composable multi-step plans, data transforms, and deterministic rules in a single turn.

> Think of it as **SQL for agent tools**: instead of pulling every raw row over the wire one tool call at a time — or letting the LLM execute arbitrary OS code on your machine — the LLM sends a small, constrained, auditable query plan, and Python runs it safely and hands back just the answer.

---

## The Problem It Solves

Most agent setups get stuck between two extremes:

| Approach | Strength | Tradeoff |
| :--- | :--- | :--- |
| **Ordinary tool calling** (1 tool/turn) | Safe, structured | High turn latency, bloated context windows from raw intermediate payloads, probabilistic LLM doing deterministic math/filtering |
| **CodeAct / Python `exec()`** | Programmable in 1 turn | Hard to sandbox safely (`__import__`, `open`, `.__class__.__mro__`, infinite loops, memory bombs) and hard to inspect statically |
| **PyLispAI Hybrid** | Programmable in 1 turn **and** statically inspectable | Closed-world evaluator exposing only explicitly registered symbols under hard budgets |

---

## Architecture & Single-Turn Flow

```text
+-------------------------------------------------------------------+
|  Python Outer Harness (Antigravity CLI `agy` / FastMCP stdio)     |
|  - LLM interaction, OAuth/auth, HTTP, files, retries, policy      |
|  - Exposes `list_primitives`, `validate_plan`, `eval_plan` (MCP)  |
+---------------------------------+---------------------------------+
                                  | S-expression plan (string)
                                  v
+-------------------------------------------------------------------+
|  Lisp / S-Expression Symbolic Core (Sandboxed, Async)             |
|  - Closed whitelist of domain tools & pure primitives only        |
|  - Threading pipelines (`->`, `->>`), `let`, `fn`, `assert`       |
|  - Static full-AST policy check + step/depth/memory/time budgets  |
+-------------------------------------------------------------------+
```

How a single turn works with `agy`:

1. **User** asks `agy` to analyze data, enforce rules, or query the workspace.
2. **`agy` (LLM)** emits **one** S-expression plan and calls `validate_plan` / `eval_plan` over MCP.
3. **Python outer harness** parses the plan → expands pipelines (`->`, `->>`) → validates symbols, arity, and effect policy across the full AST → executes inside the sandboxed evaluator using only whitelisted Python tools.
4. **Evaluator** returns only the compact final JSON result — or a structured error (`error_type`, `line`, `col`, `snippet`, `hint`) so the LLM can self-correct in one turn.

---

## Why Lisp / S-Expressions?

- **Code *is* a plain tree (AST):** Multi-step workflows compose cleanly as data pipelines:

  ```lisp
  (->> (list-files "*.json")
       (map read-json)
       (filter (fn [x] (> (:score x 0) 0.7)))
       (sort-by :score)
       (reverse)
       (take 5))
  ```

- **Closed-world sandbox by default:** No imports, no object-attribute escapes, and no Python builtins (`eval`, `exec`, `open`, `getattr`, etc.). Only symbols explicitly registered in `ToolRegistry` exist.
- **Pre-execution policy inspection (`validate_plan`):** Because the plan is a simple AST, Python scans *every* symbol reference before running anything — catching disallowed effect tiers even when a tool is hidden in value position (`(let [f nuke] (f "db"))` or `(map nuke ["db"])`).
- **Hard execution budgets:** Every evaluation step, nesting depth, collection size, output byte count, and wall-clock timeout is enforced by the evaluator itself.
- **Neuro-symbolic division of labor:**
  - **LLM (probabilistic):** Understands fuzzy human intent and emits a compact symbolic plan.
  - **Lisp core (deterministic):** Executes exact math, joins, filtering, sorting, and `assert` rule checks reproducibly.

---

## Quickstart

### Prerequisites

- **Python 3.10+** (the core `pylisp/` evaluator has **zero** third-party dependencies).
- **`fastmcp`** (required only for `mcp_server.py` and `tests/test_mcp_server.py`).
- **Google Antigravity CLI (`agy`)** for MCP plugin integration (optional for standalone CLI/REPL testing).

### Run Locally (CLI & REPL)

```bash
# Execute a pipeline
python cli.py "(->> [1 2 3 4 5] (filter (fn [x] (> x 2))) (map (fn [x] (* x 10))))"

# Dry-run validate without executing
python cli.py --validate "(let [x 1] (+ x 2))"

# Pass a JSON object or JSON file bound to `context`
python cli.py --context '{"items": [{"id": "a", "score": 0.9}, {"id": "b", "score": 0.3}]}' \
  "(->> (get context :items) (filter (fn [x] (> (:score x 0) 0.7))) (map :id))"

# Run a plan from a file against a workspace directory
python cli.py --workspace . --file plan.lisp

# Start the interactive REPL (exit/quit or Ctrl+C to leave)
python cli.py
```

Additional budget flags: `--max-steps`, `--max-depth`, `--timeout`.

### Use with Google Antigravity CLI (`agy`)

This repository ships a workspace plugin under `.agents/plugins/pylisp/` that launches `mcp_server.py` over `stdio` and includes the `pylisp-planner` skill.

Validate the plugin definition strictly:

```bash
agy plugin validate .agents/plugins/pylisp --strict
```

Open or restart `agy` inside this folder to discover the plugin automatically. It exposes three MCP tools:

| Tool | Purpose |
| :--- | :--- |
| `list_primitives(category?)` | Browse registered primitives and domain tools with signatures and effect tiers. |
| `validate_plan(expr, allow_effects?)` | Dry-run syntax, symbol, arity, and policy validation without executing. |
| `eval_plan(expr, context?, allow_effects?, max_steps?, max_depth?, timeout_s?)` | Execute a sandboxed plan and return `{ok, result, stats}` or `{ok, error}`. |

> By default, the MCP server caps allowed effects to `pure` and `read`. Set `PYLISP_ALLOW_MUTATIONS=1` in the server environment only if you register and want to permit `write` / `destructive` custom tools.

---

## Dialect & Guardrails

### Clojure/EDN-Lite Dialect

- **Literals:** numbers (`42`, `3.14`, `1e-3`), `"strings"` (with escapes and `\uXXXX`), `true`/`false` (`#t`/`#f`), `nil`/`null`, `:keywords`, `[vectors]`, `{:key val}` maps (commas act as whitespace).
- **Special forms:** `quote` / `'expr`, `if`, `cond`, `and`, `or`, `let` (sequential, both Clojure `[k v ...]` and Scheme `((k v) ...)` forms), `fn`/`lambda` (with optional `& rest`), `define`/`def`, `do`, `->` (thread-first), `->>` (thread-last).
- **Keywords as getters:** `(:score item 0)` is shorthand for `(get item :score 0)`.
- **Input payload:** Structured JSON passed via `context` is deep-copied into each plan's isolated scope and never mutated.
- **Built-in pure categories:** `math` (booleans are distinct from ints; `pow` bounds huge exponents), `logic`, `predicates`, `collections` (async-aware `map`, `filter`, `reduce`, `sort-by` with safe tie-breaking, `group-by`, `take`, `drop`, `range`, etc.), `maps` (immutable `assoc`, `dissoc`, `merge`, `get-in`, `select-keys`), `strings` (including `parse-json`/`format-json`), and `rules` (`assert`).
- **Read-only workspace tools:** `(list-files [pattern])`, `(read-text rel-path)`, `(read-json rel-path)` — confined strictly to the configured workspace root, skipping `.git`, `__pycache__`, `.venv`, `venv`, and `node_modules`.

### Guardrails

- **Effect tiers:** Every primitive/tool carries an `EffectTier` (`pure`, `read`, `write`, `destructive`), enforced both statically during `validate_plan` and at runtime as defense-in-depth.
- **Resource budgets (`BudgetConfig`):** `max_steps` (default `10_000`), `max_depth` (`48`), `timeout_s` (`5.0`), `max_collection_size` (`10_000`), and `max_output_bytes` (`262_144`). MCP calls clamp overrides to safe upper bounds.
- **Path confinement:** `read-text`, `read-json`, and `list-files` block `..` traversal, null bytes, and paths resolving outside the workspace root with `PolicyError`.
- **Structured errors:** Typed failures (`SyntaxError`, `UndefinedSymbol`, `ArityError`, `TypeError`, `PolicyError`, `BudgetExceeded`, `AssertionError`, `ToolError`) include `line`, `col`, `snippet`, and `hint` (including "Did you mean?" suggestions for typos).

---

## Project Structure

```text
PyLispAI/
├── pylisp/
│   ├── __init__.py       # Public package exports
│   ├── errors.py         # SourceSpan, snippet extraction, typed LispError hierarchy
│   ├── parser.py         # Tokenizer, AST nodes, parser, -> / ->> macro expansion
│   ├── primitives.py     # EffectTier, ToolRegistry, pure built-ins, workspace read tools
│   └── lisp_eval.py      # BudgetConfig, validate_plan, stateless async Evaluator, eval_plan
├── mcp_server.py         # FastMCP stdio server (list_primitives, validate_plan, eval_plan)
├── cli.py                # Standalone CLI runner and interactive REPL
├── .agents/
│   └── plugins/
│       └── pylisp/
│           ├── plugin.json
│           ├── mcp_config.json
│           └── skills/
│               └── pylisp-planner/
│                   └── SKILL.md
├── tests/
│   ├── __init__.py
│   ├── test_parser.py
│   ├── test_evaluator.py
│   ├── test_sandbox.py
│   └── test_mcp_server.py
└── README.md
```

---

## Testing

Run the full unit and MCP integration suite with Python's standard library test runner:

```bash
python -m unittest discover -s tests -v
```

Coverage includes parser literals/macros/span errors, special forms and primitives, sync/async tool binding and context isolation, blocked Python builtins, static + runtime policy enforcement (including higher-order/value-position leaks), step/depth/collection/output/timeout/`pow` budgets, workspace path-traversal blocking, and end-to-end `fastmcp.Client` tests against `mcp_server.build_server()`.
