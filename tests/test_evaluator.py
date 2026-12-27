"""Unit tests for PyLisp special forms, primitives, async tools, and isolation."""

from __future__ import annotations

import asyncio
import unittest

from pylisp import (
    EffectTier,
    ToolRegistry,
    eval_plan,
    eval_plan_sync,
    register_default_primitives,
    validate_plan,
)


class TestEvaluator(unittest.IsolatedAsyncioTestCase):
    def _eval(self, expr: str, context: dict | None = None, registry: ToolRegistry | None = None) -> dict:
        return eval_plan_sync(expr, context=context, registry=registry)

    def test_special_forms(self) -> None:
        # Truthiness: 0, "", [] are truthy; only false and nil are falsy.
        self.assertEqual(self._eval('(if 0 "yes" "no")')["result"], "yes")
        self.assertEqual(self._eval('(if "" "yes" "no")')["result"], "yes")
        self.assertEqual(self._eval('(if [] "yes" "no")')["result"], "yes")
        self.assertEqual(self._eval('(if false "yes" "no")')["result"], "no")
        self.assertEqual(self._eval('(if nil "yes" "no")')["result"], "no")
        self.assertIsNone(self._eval('(if false "yes")')["result"])

        # cond with :else
        cond_expr = '(cond (< 5 2) "a" (= 2 2) "b" :else "c")'
        self.assertEqual(self._eval(cond_expr)["result"], "b")
        self.assertEqual(self._eval('(cond false "a" :else "z")')["result"], "z")

        # Short-circuit and / or
        self.assertEqual(self._eval("(and false (/ 1 0))")["result"], False)
        self.assertEqual(self._eval("(or 42 (/ 1 0))")["result"], 42)
        self.assertEqual(self._eval("(and 1 2 3)")["result"], 3)
        self.assertEqual(self._eval("(or nil false \"ok\")")["result"], "ok")

        # Clojure & Scheme sequential let
        self.assertEqual(self._eval("(let [x 1 y (+ x 2)] (* y 3))")["result"], 9)
        self.assertEqual(self._eval("(let ((x 1) (y (+ x 2))) (* y 3))")["result"], 9)

        # Closures + variadic & rest
        closure_expr = """
        (let [make-adder (fn [a] (lambda [b] (+ a b)))
              add10 (make-adder 10)
              collect (fn [head & more] {:head head :more more})]
          {:sum (add10 5)
           :packed (collect 1 2 3 4)})
        """
        self.assertEqual(
            self._eval(closure_expr)["result"],
            {"sum": 15, "packed": {"head": 1, "more": [2, 3, 4]}},
        )

        # Recursive define & do
        fact_expr = """
        (define fact
          (fn [n]
            (if (<= n 1) 1 (* n (fact (- n 1))))))
        (fact 6)
        """
        self.assertEqual(self._eval(fact_expr)["result"], 720)

        # quote
        self.assertEqual(self._eval("'(+ 1 2)")["result"], ["+", 1, 2])

    def test_math_and_bool_distinction(self) -> None:
        self.assertEqual(self._eval("(+ 1 2 3)")["result"], 6)
        self.assertEqual(self._eval("(- 5)")["result"], -5)
        self.assertEqual(self._eval("(- 10 3 2)")["result"], 5)
        self.assertEqual(self._eval("(* 2 3 4)")["result"], 24)
        self.assertEqual(self._eval("(/ 10 4)")["result"], 2.5)
        self.assertEqual(self._eval("(// 10 3)")["result"], 3)
        self.assertEqual(self._eval("(mod 10 3)")["result"], 1)
        self.assertEqual(self._eval("(abs -9)")["result"], 9)
        self.assertEqual(self._eval("(min [5 2 8])")["result"], 2)
        self.assertEqual(self._eval("(max 5 2 8)")["result"], 8)
        self.assertEqual(self._eval("(round 3.14159 2)")["result"], 3.14)
        self.assertEqual(self._eval("(floor 3.9)")["result"], 3)
        self.assertEqual(self._eval("(ceil 3.1)")["result"], 4)
        self.assertEqual(self._eval("(pow 2 10)")["result"], 1024)
        self.assertEqual(self._eval("(sum [1 2 3 4])")["result"], 10)

        # Bool is NOT a number and NOT equal to 1/0.
        self.assertIs(self._eval("(number? true)")["result"], False)
        self.assertIs(self._eval("(number? false)")["result"], False)
        self.assertIs(self._eval("(bool? true)")["result"], True)
        self.assertIs(self._eval("(= 1 true)")["result"], False)
        self.assertIs(self._eval("(= 0 false)")["result"], False)
        self.assertIs(self._eval("(= 1 1.0)")["result"], True)
        self.assertIs(self._eval("(!= 1 2)")["result"], True)
        self.assertIs(self._eval("(not= 1 1)")["result"], False)
        self.assertEqual(self._eval("(+ true 1)")["error"]["error_type"], "TypeError")
        self.assertEqual(self._eval("(/ 1 0)")["error"]["error_type"], "TypeError")

    def test_predicates(self) -> None:
        self.assertIs(self._eval("(nil? nil)")["result"], True)
        self.assertIs(self._eval("(some? 0)")["result"], True)
        self.assertIs(self._eval("(empty? [])")["result"], True)
        self.assertIs(self._eval('(empty? "")')["result"], True)
        self.assertIs(self._eval("(empty? {})")["result"], True)
        self.assertIs(self._eval("(list? [1 2])")["result"], True)
        self.assertIs(self._eval("(map? {:a 1})")["result"], True)
        self.assertIs(self._eval('(string? "x")')["result"], True)
        self.assertIs(self._eval("(fn? map)")["result"], True)
        self.assertIs(self._eval("(fn? (fn [x] x))")["result"], True)

    def test_collections(self) -> None:
        expr = """
        {:mapped (map (fn [x] (* x 2)) [1 2 3])
         :filtered (filter (fn [x] (= (mod x 2) 0)) (range 6))
         :reduced (reduce + 10 [1 2 3])
         :reduced_no_init (reduce + [1 2 3 4])
         :sorted (sort [3 1 2])
         :rev (reverse [1 2 3])
         :taken (take 2 [10 20 30])
         :dropped (drop 2 [10 20 30])
         :first (first [10 20])
         :last (last [10 20])
         :rest (rest [10 20 30])
         :nth (nth [10 20] 5 :missing)
         :concat (concat [1] [2 3])
         :append (append [1 2] 3)
         :flat (flatten [[1 2] 3 [4]])
         :distinct (distinct [1 2 1 3 2 true 1])
         :zip (zip [1 2] ["a" "b"])
         :count (count [1 2 3])
         :contains (contains? [1 2 3] 2)
         :any (any? (fn [x] (> x 2)) [1 2 3])
         :all (all? (fn [x] (> x 0)) [1 2 3])}
        """
        res = self._eval(expr)
        self.assertTrue(res["ok"], res)
        self.assertEqual(
            res["result"],
            {
                "mapped": [2, 4, 6],
                "filtered": [0, 2, 4],
                "reduced": 16,
                "reduced_no_init": 10,
                "sorted": [1, 2, 3],
                "rev": [3, 2, 1],
                "taken": [10, 20],
                "dropped": [30],
                "first": 10,
                "last": 20,
                "rest": [20, 30],
                "nth": ":missing",
                "concat": [1, 2, 3],
                "append": [1, 2, 3],
                "flat": [1, 2, 3, 4],
                "distinct": [1, 2, 3, True],
                "zip": [[1, "a"], [2, "b"]],
                "count": 3,
                "contains": True,
                "any": True,
                "all": True,
            },
        )

    def test_sort_by_with_ties_and_group_by(self) -> None:
        # Tied numeric keys on dict items must NOT crash comparing dicts.
        expr = """
        (let [items [{:id "a" :score 2} {:id "b" :score 2} {:id "c" :score 1}]]
          {:sorted (->> items (sort-by :score) (map :id))
           :grouped (group-by :score items)})
        """
        res = self._eval(expr)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["result"]["sorted"], ["c", "a", "b"])
        self.assertEqual(len(res["result"]["grouped"]["2"]), 2)

    def test_maps_and_immutability(self) -> None:
        expr = """
        (let [m {:a 1 :b {:c 2}}
              m2 (assoc m :d 4)
              m3 (dissoc m2 :a)
              m4 (merge m3 {:e 5} nil)]
          {:orig_keys (keys m)
           :vals (vals (select-keys m4 [:d :e]))
           :entries (entries {:x 1})
           :get_in (get-in m [:b :c])
           :get_in_miss (get-in m [:b :missing] "fallback")
           :kw_call (:a m 99)
           :kw_default (:nope m 99)
           :m4 m4})
        """
        res = self._eval(expr)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["result"]["orig_keys"], ["a", "b"])
        self.assertEqual(res["result"]["vals"], [4, 5])
        self.assertEqual(res["result"]["entries"], [["x", 1]])
        self.assertEqual(res["result"]["get_in"], 2)
        self.assertEqual(res["result"]["get_in_miss"], "fallback")
        self.assertEqual(res["result"]["kw_call"], 1)
        self.assertEqual(res["result"]["kw_default"], 99)
        self.assertNotIn("a", res["result"]["m4"])

    def test_strings_json_and_assert(self) -> None:
        expr = """
        (let [raw (format-json {:msg "  Hello, World  "})
              parsed (parse-json raw)
              cleaned (-> parsed :msg trim lower (replace "world" "lisp"))]
          (assert (starts-with? cleaned "hello") "bad prefix")
          (assert (ends-with? cleaned "lisp") "bad suffix")
          (assert (includes? cleaned ",") "missing comma")
          {:cleaned cleaned
           :joined (join "-" (split "a,b,c" ","))
           :upper (upper "ok")
           :str (str "n=" 3 " ok=" true " empty=" nil)})
        """
        res = self._eval(expr)
        self.assertTrue(res["ok"], res)
        self.assertEqual(
            res["result"],
            {
                "cleaned": "hello, lisp",
                "joined": "a-b-c",
                "upper": "OK",
                "str": "n=3 ok=true empty=",
            },
        )
        fail = self._eval('(assert false "rule violated")')
        self.assertFalse(fail["ok"])
        self.assertEqual(fail["error"]["error_type"], "AssertionError")
        self.assertEqual(fail["error"]["message"], "rule violated")

    async def test_async_and_sync_tools_with_sort_by(self) -> None:
        reg = register_default_primitives(ToolRegistry())

        def sync_bonus(x: int) -> int:
            return x + 1

        async def async_score(item: dict) -> float:
            await asyncio.sleep(0.001)
            return item["base"] * 1.5

        reg.register_tool("sync-bonus", sync_bonus, effect=EffectTier.PURE, min_arity=1, max_arity=1)
        reg.register_tool("async-score", async_score, effect=EffectTier.READ, min_arity=1, max_arity=1)

        payload = {"items": [{"id": "x", "base": 2}, {"id": "y", "base": 5}, {"id": "z", "base": 3}]}
        plan = """
        (->> (get context :items)
             (sort-by (fn [it] (- (async-score it))))
             (take 2)
             (map (fn [it] {:id (:id it) :bonus (sync-bonus (:base it))})))
        """
        res = await eval_plan(plan, registry=reg, context=payload)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["result"], [{"id": "y", "bonus": 6}, {"id": "z", "bonus": 4}])
        self.assertEqual(res["stats"]["max_effect"], "read")
        # Context dict must never be mutated.
        self.assertEqual(payload["items"][0]["id"], "x")

    def test_consecutive_evals_are_isolated(self) -> None:
        r1 = self._eval("(def leaked 99) leaked")
        self.assertTrue(r1["ok"])
        r2 = self._eval("leaked")
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["error"]["error_type"], "UndefinedSymbol")

    def test_validate_plan_did_you_mean_hint(self) -> None:
        v = validate_plan("(fliter (fn [x] true) [1 2])")
        self.assertFalse(v.valid)
        self.assertEqual(v.errors[0]["error_type"], "UndefinedSymbol")
        self.assertIn("filter", v.errors[0].get("hint", ""))


if __name__ == "__main__":
    unittest.main()
