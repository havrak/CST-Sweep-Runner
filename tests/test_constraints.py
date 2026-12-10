"""
Tests for derived symbols and viability constraints.

The point of this module is that a sweep may not compute a unit cell that cannot
be built. The realistic case is the elliptical pillar: `a` and `ratio` are swept
independently, but the ellipse has to fit inside the square cell, which couples
them. These tests pin the evaluator's whitelist, the filtering behaviour and the
round-trip through TOML.

Nothing here needs CST.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sweeprunner.constraints import (
    Constraint,
    Symbols,
    check_name_clashes,
    evaluate,
    referenced_names,
)
from sweeprunner.spec import (
    ParameterSpec,
    SpecError,
    SweepSpec,
    TouchstoneSpec,
    parse_spec,
    to_toml,
)


# --------------------------------------------------------------------------- #
# Expression evaluation
# --------------------------------------------------------------------------- #

class TestEvaluator:
    def test_arithmetic(self):
        assert evaluate("2 + 3 * 4", {}) == 14
        assert evaluate("(2 + 3) * 4", {}) == 20
        assert evaluate("2 ** 10", {}) == 1024
        assert evaluate("-x", {"x": 5}) == -5

    def test_functions(self):
        assert evaluate("sqrt(16)", {}) == 4.0
        assert evaluate("hypot(3, 4)", {}) == 5.0
        assert evaluate("max(1, 7, 3)", {}) == 7

    def test_constants(self):
        assert evaluate("pi", {}) == pytest.approx(3.141592653589793)

    def test_comparison_returns_bool(self):
        assert evaluate("1 < 2", {}) is True
        assert evaluate("2 < 1", {}) is False

    def test_chained_comparison(self):
        assert evaluate("1 < 2 < 3", {}) is True
        assert evaluate("1 < 2 < 2", {}) is False

    def test_boolean_operators(self):
        assert evaluate("a and b", {"a": True, "b": True}) is True
        assert evaluate("a or b", {"a": False, "b": False}) is False
        assert evaluate("not a", {"a": False}) is True

    @pytest.mark.parametrize("expr", [
        "x.real",              # attribute access
        "x[0]",                # subscript
        "(lambda: 1)()",       # lambda
        "[1, 2][0]",           # list literal
        "{'a': 1}",            # dict literal
        "f(x=1)",              # keyword argument
        "x if y else z",       # conditional expression
    ])
    def test_rejects_non_arithmetic_syntax(self, expr):
        with pytest.raises(SpecError):
            evaluate(expr, {"x": 1, "y": 1, "z": 1, "f": abs})

    def test_rejects_statement(self):
        with pytest.raises(SpecError):
            evaluate("x = 1", {"x": 1})

    def test_rejects_unknown_name(self):
        with pytest.raises(SpecError):
            evaluate("nope + 1", {})

    def test_syntax_error_becomes_spec_error(self):
        with pytest.raises(SpecError):
            evaluate("1 +", {})

    def test_division_by_zero_becomes_spec_error(self):
        with pytest.raises(SpecError):
            evaluate("1/0", {})

    def test_referenced_names_skips_functions(self):
        assert referenced_names("sqrt(a) + b") == {"a", "b"}

    def test_referenced_names_bad_syntax(self):
        with pytest.raises(SpecError):
            referenced_names("a +")


# --------------------------------------------------------------------------- #
# Constraint
# --------------------------------------------------------------------------- #

class TestConstraint:
    def test_holds(self):
        assert Constraint("a <= 2").holds({"a": 2}) is True
        assert Constraint("a <= 2").holds({"a": 3}) is False

    def test_rejects_empty(self):
        with pytest.raises(SpecError):
            Constraint("   ")

    def test_rejects_syntax_error_at_construction(self):
        with pytest.raises(SpecError):
            Constraint("a <")

    def test_rejects_non_boolean_result(self):
        """A bare number is a mistake, not a truthiness test."""
        with pytest.raises(SpecError, match="comparison"):
            Constraint("a").holds({"a": 1})


# --------------------------------------------------------------------------- #
# Symbols
# --------------------------------------------------------------------------- #

class TestSymbols:
    def test_literals_resolve(self):
        assert Symbols({"h": 0.6}).resolve({}) == {"h": 0.6}

    def test_derived_resolves_in_order(self):
        symbols = Symbols({"a": 1.0, "b": "a * 2", "c": "b + 1"})
        assert symbols.resolve({}) == {"a": 1.0, "b": 2.0, "c": 3.0}

    def test_derived_may_use_swept_values(self):
        """The whole reason a derived symbol is stored as an expression."""
        symbols = Symbols({"limit": "P/2 * sqrt(2) / sqrt(1 + 1/ratio**2)"})
        resolved = symbols.resolve({"P": 4.0, "ratio": 1.0})
        assert resolved["limit"] == pytest.approx(2.0 * 1.4142135623730951 / 1.4142135623730951)

    def test_validate_checks_names_not_values(self):
        """
        Values are not evaluated here on purpose: a symbol like `1/(ratio - 1)`
        is fine until ratio happens to equal 1, and validate() must not depend on
        which values the sweep happens to contain.
        """
        symbols = Symbols({"limit": "1/(ratio - 1)"})
        symbols.validate(["ratio"])

    def test_validate_rejects_unknown_name(self):
        symbols = Symbols({"limit": "nope * 2"})
        with pytest.raises(SpecError, match="nope"):
            symbols.validate(["ratio"])

    def test_rejects_bad_identifier(self):
        with pytest.raises(SpecError):
            Symbols({"not a name": 1.0})

    def test_rejects_bad_value_type(self):
        with pytest.raises(SpecError):
            Symbols({"x": [1, 2]})

    def test_rejects_constant_shadowing_parameter(self):
        with pytest.raises(SpecError, match="shadow"):
            check_name_clashes(["a"], Symbols({"a": 1.0}))


# --------------------------------------------------------------------------- #
# Filtering inside a spec
# --------------------------------------------------------------------------- #

def _spec(**kwargs) -> SweepSpec:
    """A two-parameter spec with sane defaults, overridden by kwargs."""
    base = dict(
        project_path=Path("model.cst"),
        output_dir=Path("out"),
        prefix="sweep",
        parameters=[
            ParameterSpec("ratio", np.array([1.0, 2.0, 4.0])),
            ParameterSpec("a", np.array([1.0, 1.5, 2.0])),
        ],
        touchstone=TouchstoneSpec(terms=["S1,1"]),
    )
    base.update(kwargs)
    return SweepSpec(**base)


class TestFiltering:
    def test_no_constraints_keeps_everything(self):
        spec = _spec()
        assert spec.n_combinations == 9
        assert spec.total_runs == 9
        assert spec.n_filtered == 0

    def test_constraint_removes_combinations(self):
        spec = _spec(constraints=[Constraint("a <= ratio")])
        # ratio=1 keeps a=1.0; ratio=2 keeps 1.0,1.5,2.0; ratio=4 keeps all.
        assert spec.total_runs == 7
        assert spec.n_filtered == 2

    def test_run_ids_are_contiguous_after_filtering(self):
        """Run IDs must be 1..N of the survivors, not of the full product."""
        spec = _spec(constraints=[Constraint("a <= ratio")])
        ids = [run_id for run_id, _ in spec.combinations()]
        assert ids == list(range(1, spec.total_runs + 1))

    def test_survivors_satisfy_the_constraint(self):
        spec = _spec(constraints=[Constraint("a <= ratio")])
        for _, values in spec.combinations():
            assert values["a"] <= values["ratio"]

    def test_multiple_constraints_are_anded(self):
        spec = _spec(constraints=[Constraint("a <= ratio"),
                                  Constraint("a >= 1.5")])
        values = [v["a"] for _, v in spec.combinations()]
        assert min(values) == 1.5

    def test_derived_symbol_in_constraint(self):
        spec = _spec(
            symbols=Symbols({"limit": "ratio * 0.6"}),
            constraints=[Constraint("a <= limit")],
        )
        for _, values in spec.combinations():
            assert values["a"] <= values["ratio"] * 0.6

    def test_over_filtering_everything_is_allowed_but_visible(self):
        spec = _spec(constraints=[Constraint("a > 99")])
        assert spec.total_runs == 0
        assert spec.n_filtered == 9
        assert list(spec.combinations()) == []

    def test_unknown_name_in_constraint_rejected(self):
        with pytest.raises(SpecError, match="unknown name"):
            _spec(constraints=[Constraint("a <= missing")])

    def test_summary_reports_filtered_count(self):
        spec = _spec(constraints=[Constraint("a <= ratio")])
        assert "2 of 9" in spec.summary()


# --------------------------------------------------------------------------- #
# The real geometric viability constraint
# --------------------------------------------------------------------------- #

class TestEllipseFitsCell:
    """
    The constraint from the thesis model: an elliptical pillar of semi-major axis
    `a` and aspect `ratio = a/b` must fit inside a square cell of period P.
    """

    P = 4.0

    def limit(self, ratio: float) -> float:
        return self.P / 2 * 2 ** 0.5 / (1 + 1 / ratio ** 2) ** 0.5

    def test_limit_matches_closed_form(self):
        symbols = Symbols({
            "P": self.P,
            "a_max": "P/2 * sqrt(2) / sqrt(1 + 1/ratio**2)",
        })
        for ratio in (1.0, 1.5, 2.0, 3.0):
            resolved = symbols.resolve({"ratio": ratio})
            assert resolved["a_max"] == pytest.approx(self.limit(ratio))

    def test_limit_grows_with_ratio(self):
        """This is why the problem exists: one `a` range cannot suit all ratios."""
        assert self.limit(1.0) < self.limit(2.0) < self.limit(3.0)

    def test_limit_is_bounding_box_corner(self):
        """
        At the limit the ellipse bounding box touches the cell corner. b = a/ratio,
        so the half-diagonal is sqrt(a**2 + b**2) = a*sqrt(1 + 1/ratio**2).
        """
        for ratio in (1.0, 2.0, 3.0):
            a = self.limit(ratio)
            b = a / ratio
            assert (a ** 2 + b ** 2) ** 0.5 == pytest.approx(self.P / 2 * 2 ** 0.5)

    def test_filters_the_documented_case(self):
        spec = _spec(
            parameters=[
                ParameterSpec("ratio", np.array([1.0, 2.0, 3.0])),
                ParameterSpec("a", np.array([1.0, 1.5, 2.0, 2.5])),
            ],
            symbols=Symbols({
                "P": self.P,
                "a_max": "P/2 * sqrt(2) / sqrt(1 + 1/ratio**2)",
            }),
            constraints=[Constraint("a <= a_max")],
        )
        survivors = [values for _, values in spec.combinations()]
        assert survivors
        for values in survivors:
            assert values["a"] <= self.limit(values["ratio"]) + 1e-12
        # ratio=1 is the circular pillar: a_max = P/2 = 2.0, so of the four
        # values only 2.5 is dropped. That is the whole point of the filter.
        assert [v["a"] for v in survivors if v["ratio"] == 1.0] == [1.0, 1.5, 2.0]
        assert [v["a"] for v in survivors if v["ratio"] == 3.0] == [1.0, 1.5, 2.0, 2.5]

    def test_thesis_numbers_with_clearance_chain(self):
        """
        The same constants chain the example spec uses, with the thesis values:
        P_ratio = 0.4 at 30 GHz, and a 0.01 mm clearance off the cell edge.
        """
        symbols = Symbols({
            "P_ratio": 0.4,
            "lambda0": 299.792458 / 30,
            "P": "P_ratio * lambda0",
            "a_max": "P/2 * sqrt(2) / sqrt(1 + 1/ratio**2)",
            "clearance": 0.01,
            "a_limit": "a_max - clearance",
        })
        period = 0.4 * 299.792458 / 30
        for ratio in (1.0, 2.0, 3.0):
            resolved = symbols.resolve({"ratio": ratio})
            expected = period / 2 * 2 ** 0.5 / (1 + 1 / ratio ** 2) ** 0.5 - 0.01
            assert resolved["a_limit"] == pytest.approx(expected)
        # ratio = 3 really does buy a longer pillar than the circular case.
        assert (symbols.resolve({"ratio": 3.0})["a_limit"]
                > symbols.resolve({"ratio": 1.0})["a_limit"])


# --------------------------------------------------------------------------- #
# TOML round trip
# --------------------------------------------------------------------------- #

class TestTomlRoundTrip:
    def test_constants_and_constraints_survive(self):
        spec = _spec(
            symbols=Symbols({"H_base": 0.6, "a_max": "H_base * ratio"}),
            constraints=[Constraint("a <= a_max")],
        )
        reloaded = parse_spec_text(to_toml(spec))
        assert reloaded.symbols.constants == spec.symbols.constants
        assert [c.expr for c in reloaded.constraints] == ["a <= a_max"]
        assert reloaded.total_runs == spec.total_runs

    def test_numbers_written_as_numbers_and_expressions_as_strings(self):
        spec = _spec(symbols=Symbols({"h": 0.6, "k": "h * 2"}))
        text = to_toml(spec)
        assert "h = 0.6" in text
        assert 'k = "h * 2"' in text

    def test_missing_expr_rejected(self):
        with pytest.raises(SpecError, match="expr"):
            parse_spec_text("""
[project]
path = "model.cst"

[output]
dir = "out"

[[parameter]]
name = "a"
points = [1.0, 2.0]

[[constraint]]
note = "no expr here"
""")

    def test_bad_constraint_names_the_entry(self):
        with pytest.raises(SpecError, match="#1"):
            parse_spec_text("""
[project]
path = "model.cst"

[output]
dir = "out"

[[parameter]]
name = "a"
points = [1.0, 2.0]

[[constraint]]
expr = "a <"
""")


def parse_spec_text(text: str) -> SweepSpec:
    """parse_spec over a temporary file, so the TOML path is exercised."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "spec.toml"
        path.write_text(text, encoding="utf-8")
        return parse_spec(path)
