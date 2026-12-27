"""Unit tests for the PyLisp tokenizer, parser, and threading macro expander."""

from __future__ import annotations

import unittest

from pylisp.errors import LispArityError, LispSyntaxError
from pylisp.parser import (
    Keyword,
    SAtom,
    SList,
    SMap,
    SVector,
    Symbol,
    expand_macros,
    parse,
    parse_and_expand,
    tokenize,
)


class TestParser(unittest.TestCase):
    def test_atoms_and_literals(self) -> None:
        self.assertEqual(parse("42"), SAtom(42, parse("42").span))
        self.assertEqual(parse("-17").value, -17)
        self.assertAlmostEqual(parse("3.14").value, 3.14)
        self.assertAlmostEqual(parse("1e-3").value, 0.001)
        self.assertAlmostEqual(parse(".5").value, 0.5)
        self.assertIs(parse("true").value, True)
        self.assertIs(parse("#t").value, True)
        self.assertIs(parse("false").value, False)
        self.assertIs(parse("#f").value, False)
        self.assertIsNone(parse("nil").value)
        self.assertIsNone(parse("null").value)
        self.assertEqual(parse(":score").value, Keyword("score"))
        self.assertEqual(parse("->").value, Symbol("->"))
        self.assertEqual(parse("->>").value, Symbol("->>"))
        self.assertEqual(parse("-").value, Symbol("-"))
        self.assertEqual(parse("+").value, Symbol("+"))

    def test_strings_escapes_comments_and_commas(self) -> None:
        src = '; leading comment\n["hi\\n\\t\\"\\\\\\/\\b\\f\\u0041", "ok"] ; trailing'
        node = parse(src)
        self.assertIsInstance(node, SVector)
        self.assertEqual(node.items[0].value, 'hi\n\t"\\/\b\fA')
        self.assertEqual(node.items[1].value, "ok")

    def test_map_vector_and_quote(self) -> None:
        node = parse('{:a 1, :b [2 3], :c \'foo}')
        self.assertIsInstance(node, SMap)
        self.assertEqual(len(node.pairs), 3)
        self.assertEqual(node.pairs[0][0].value, Keyword("a"))
        self.assertEqual(node.pairs[0][1].value, 1)
        self.assertIsInstance(node.pairs[1][1], SVector)
        quoted = node.pairs[2][1]
        self.assertIsInstance(quoted, SList)
        self.assertEqual(quoted.items[0].value, Symbol("quote"))
        self.assertEqual(quoted.items[1].value, Symbol("foo"))

    def test_multiple_top_level_forms_wrap_in_do(self) -> None:
        node = parse("(def x 1)\n(+ x 2)")
        self.assertIsInstance(node, SList)
        self.assertEqual(node.items[0].value, Symbol("do"))
        self.assertEqual(len(node.items), 3)

    def test_thread_first_and_thread_last(self) -> None:
        # -> inserts at index 1 and wraps bare keywords/symbols.
        t1 = parse_and_expand("(-> m :a (assoc :b 2) count)")
        self.assertIsInstance(t1, SList)
        self.assertEqual(t1.items[0].value, Symbol("count"))
        inner = t1.items[1]
        self.assertEqual(inner.items[0].value, Symbol("assoc"))
        self.assertEqual(inner.items[2].value, Keyword("b"))
        self.assertEqual(inner.items[3].value, 2)
        self.assertEqual(inner.items[1].items[0].value, Keyword("a"))
        self.assertEqual(inner.items[1].items[1].value, Symbol("m"))

        # ->> appends at end.
        t2 = parse_and_expand("(->> xs (filter f) (take 3))")
        self.assertEqual(t2.items[0].value, Symbol("take"))
        self.assertEqual(t2.items[1].value, 3)
        self.assertEqual(t2.items[2].items[0].value, Symbol("filter"))
        self.assertEqual(t2.items[2].items[1].value, Symbol("f"))
        self.assertEqual(t2.items[2].items[2].value, Symbol("xs"))

    def test_threading_inside_quote_not_expanded(self) -> None:
        node = parse_and_expand("'(-> a (b c))")
        self.assertEqual(node.items[0].value, Symbol("quote"))
        self.assertEqual(node.items[1].items[0].value, Symbol("->"))

    def test_threading_empty_raises_arity_error(self) -> None:
        with self.assertRaises(LispArityError):
            parse_and_expand("(->)")
        with self.assertRaises(LispArityError):
            parse_and_expand("(->>)")

    def test_syntax_errors_include_spans(self) -> None:
        cases = [
            ("", "Empty"),
            ("   ; only comment\n", "Empty"),
            ("(+ 1 2", "Unclosed"),
            ("[1 2 3", "Unclosed"),
            ("{:a 1", "Unclosed"),
            ("(+ 1 2]", "Mismatched"),
            (")", "Unexpected closing"),
            ("{:a 1 :b}", "even number"),
            ('"unterminated', "Unterminated string"),
            ('"\\u12zz"', "Invalid \\u"),
            (":", "Empty keyword"),
            ("'", "Expected expression"),
            ("1e999", "Non-finite"),
        ]
        for src, expected_substr in cases:
            with self.subTest(src=src):
                with self.assertRaises(LispSyntaxError) as ctx:
                    parse_and_expand(src)
                self.assertIn(expected_substr, ctx.exception.message)
                d = ctx.exception.to_dict()
                self.assertEqual(d["error_type"], "SyntaxError")
                if src.strip() and not src.strip().startswith(";"):
                    self.assertIn("line", d)
                    self.assertIn("col", d)

    def test_multiline_error_location(self) -> None:
        src = "(let [x 1]\n  (+ x\n    :))"
        # Colon followed by closing paren produces empty keyword at line 3, col 5.
        with self.assertRaises(LispSyntaxError) as ctx:
            tokenize(src)
        self.assertEqual(ctx.exception.span.line, 3)
        self.assertEqual(ctx.exception.span.col, 5)

    def test_deep_nesting_guard(self) -> None:
        deep = "(" * 140 + "1" + ")" * 140
        with self.assertRaises(LispSyntaxError):
            parse(deep)


if __name__ == "__main__":
    unittest.main()
