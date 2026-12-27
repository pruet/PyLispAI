---
name: pylisp-planner
description: >-
  Use this skill when composing, validating, or executing multi-step data
  pipelines, deterministic rules, or read-only workspace queries with the
  pylisp MCP server tools (`eval_plan`, `validate_plan`, `list_primitives`).
---

# PyLisp Planner

Use `pylisp` to collapse multi-step filtering, mapping, sorting, aggregation,
and rule assertions into a single deterministic S-expression evaluation.

## Available MCP Tools

1. `list_primitives(category?)` — Discover registered functions, signatures, and effect tiers.
2. `validate_plan(expr, allow_effects?)` — Dry-run syntax, symbol, arity, and policy validation.
3. `eval_plan(expr, context?, allow_effects?, max_steps?, max_depth?, timeout_s?)` — Execute a sandboxed plan and return `{ok, result, stats}` or `{ok, error}`.

## Syntax Cheatsheet

- **Literals:** `42`, `3.14`, `"text"`, `true`, `false`, `nil`, `:keyword`, `[1 2 3]`, `{:k "v"}`
- **Special forms:** `quote` / `'x`, `if`, `cond`, `and`, `or`, `let`, `fn`/`lambda`, `define`/`def`, `do`, `->`, `->>`
- **Keywords as getters:** `(:name user "unknown")` is equivalent to `(get user :name "unknown")`
- **Input payload:** Pass structured data via `context` and access it as the `context` symbol.
- **Read-only workspace tools:** `(list-files [pattern])`, `(read-text rel-path)`, `(read-json rel-path)`

## Examples

Filter, sort, and take top items in one turn:

```lisp
(->> (get context :items)
     (filter (fn [x] (>= (:score x 0) 0.7)))
     (sort-by (fn [x] (- (:score x))))
     (take 5)
     (map (fn [x] (select-keys x [:id :score]))))
```

Thread-first lookup and rule assertion:

```lisp
(let [cfg (read-json "config.json")
      retries (-> cfg :http :retries)]
  (assert (and (number? retries) (<= retries 5)) "retries out of bounds")
  {:retries retries})
```

## Workflow

1. For unfamiliar tasks or tools, call `list_primitives`.
2. For complex or untrusted plans, run `validate_plan` first to verify policy and arity.
3. Run `eval_plan` and use the structured error (`error_type`, `line`, `col`, `snippet`, `hint`) to fix issues in one turn.
