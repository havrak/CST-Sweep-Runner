"""
Guard expressions: named symbols and the constraints that filter a sweep.

Why this exists
---------------
A sweep over independent parameter ranges computes the full Cartesian product,
including configurations that are not physically realisable. The unit-cell case
is the motivating one: the period `P` is fixed by `P_ratio`, but the ellipse's
semi-major axis `a` and its aspect `ratio` are coupled, because the ellipse must
fit inside the square cell:

    a <= (P/2) * sqrt(2) / sqrt(1 + 1/ratio**2)

Sweeping `a` over one range while stepping `ratio` therefore produces cells whose
bounding box exceeds the cell for small `ratio`, and wastes solver time. The fix
is to let the spec state such conditions directly:

    [constants]
    P_ratio = 0.4
    lambda0 = 9.9931
    P       = "P_ratio * lambda0"
    a_max   = "P/2 * sqrt(2) / sqrt(1 + 1/ratio**2)"

    [[constraint]]
    expr = "a <= a_max"

A `[constants]` entry is either a number or an expression string. Entries are
evaluated in declaration order, so a later one may use an earlier one. An entry
that refers to a swept parameter is simply re-evaluated for every configuration;
`a_max` above is of that kind. Derived symbols are never sent to CST, they only
exist to make constraints readable.

Evaluation
----------
Expressions are parsed with `ast.parse` and walked against a whitelist of node
types. `eval` is never used, so an expression cannot reach an attribute, a
subscript, a comprehension or a lambda, and a spec file cannot execute anything.
Only `math` functions from `_FUNCTIONS` are callable.

A `[[constraint]]` must evaluate to a boolean; a numeric expression is rejected
with a message asking for a comparison, because "truthy" and "passes" are not the
same idea and guessing would silently keep or drop runs.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

from .errors import SpecError


# --------------------------------------------------------------------------- #
# Callable surface
# --------------------------------------------------------------------------- #

_FUNCTIONS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "hypot": math.hypot,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "degrees": math.degrees,
    "radians": math.radians,
    "floor": math.floor,
    "ceil": math.ceil,
    "abs": abs,
    "min": min,
    "max": max,
}

# Constants usable by name in any expression.
_CONSTANT_NAMES: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_BIN_OPS = {
    ast.Add: lambda x, y: x + y,
    ast.Sub: lambda x, y: x - y,
    ast.Mult: lambda x, y: x * y,
    ast.Div: lambda x, y: x / y,
    ast.Pow: lambda x, y: x ** y,
    ast.Mod: lambda x, y: x % y,
}

_UNARY_OPS = {
    ast.UAdd: lambda x: +x,
    ast.USub: lambda x: -x,
    ast.Not: lambda x: not x,
}

_COMPARE_OPS = {
    ast.Lt: lambda x, y: x < y,
    ast.LtE: lambda x, y: x <= y,
    ast.Gt: lambda x, y: x > y,
    ast.GtE: lambda x, y: x >= y,
    ast.Eq: lambda x, y: x == y,
    ast.NotEq: lambda x, y: x != y,
}

_BOOL_OPS = {
    ast.And: lambda xs: all(xs),
    ast.Or: lambda xs: any(xs),
}


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def _evaluate_node(node: ast.AST, scope: Mapping[str, float]) -> Any:
    """Walk a whitelisted AST node. Anything outside the whitelist is refused."""

    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body, scope)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise SpecError(
                f"only numeric literals are allowed, got {node.value!r}")
        return float(node.value)

    if isinstance(node, ast.Name):
        if node.id in scope:
            return scope[node.id]
        if node.id in _CONSTANT_NAMES:
            return _CONSTANT_NAMES[node.id]
        raise SpecError(f"unknown name {node.id!r} in expression")

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise SpecError(
                f"operator {type(node.op).__name__} is not allowed")
        return op(_evaluate_node(node.left, scope),
                  _evaluate_node(node.right, scope))

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise SpecError(
                f"operator {type(node.op).__name__} is not allowed")
        return op(_evaluate_node(node.operand, scope))

    if isinstance(node, ast.Compare):
        left = _evaluate_node(node.left, scope)
        for op_node, comparator in zip(node.ops, node.comparators):
            op = _COMPARE_OPS.get(type(op_node))
            if op is None:
                raise SpecError(
                    f"comparison {type(op_node).__name__} is not allowed")
            right = _evaluate_node(comparator, scope)
            if not op(left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.BoolOp):
        op = _BOOL_OPS.get(type(node.op))
        if op is None:
            raise SpecError(
                f"boolean operator {type(node.op).__name__} is not allowed")
        return op([_evaluate_node(v, scope) for v in node.values])

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise SpecError("only direct calls to known functions are allowed")
        func = _FUNCTIONS.get(node.func.id)
        if func is None:
            raise SpecError(
                f"unknown function {node.func.id!r}; available: "
                + ", ".join(sorted(_FUNCTIONS)))
        if node.keywords:
            raise SpecError("keyword arguments are not allowed")
        args = [_evaluate_node(a, scope) for a in node.args]
        return func(*args)

    raise SpecError(
        f"{type(node).__name__} is not allowed in an expression")


def evaluate(expr: str, scope: Mapping[str, float]) -> Any:
    """
    Evaluate an arithmetic expression against `scope`.

    Raises SpecError for a syntax error, an unknown name, a disallowed construct
    or a numeric failure such as division by zero.
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise SpecError(f"cannot parse expression {expr!r}: {exc.msg}") from None

    try:
        return _evaluate_node(tree, scope)
    except SpecError:
        raise
    except ZeroDivisionError:
        raise SpecError(f"division by zero in expression {expr!r}") from None
    except (OverflowError, ValueError, TypeError) as exc:
        raise SpecError(f"cannot evaluate {expr!r}: {exc}") from None


# --------------------------------------------------------------------------- #
# Constraints
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Constraint:
    """A boolean condition a configuration must satisfy to be run."""

    expr: str
    # Parsed once at construction; excluded from equality and repr so that a
    # round-trip comparison of two specs depends only on the source text.
    _tree: ast.Expression = field(compare=False, repr=False, default=None)

    def __post_init__(self) -> None:
        if not self.expr.strip():
            raise SpecError("a constraint has an empty expression")
        try:
            tree = ast.parse(self.expr, mode="eval")
        except SyntaxError as exc:
            raise SpecError(
                f"cannot parse constraint {self.expr!r}: {exc.msg}") from None
        object.__setattr__(self, "_tree", tree)

    def holds(self, scope: Mapping[str, float]) -> bool:
        """True when the configuration satisfies this constraint."""
        try:
            result = _evaluate_node(self._tree, scope)
        except SpecError:
            raise
        except ZeroDivisionError:
            raise SpecError(
                f"division by zero in constraint {self.expr!r}") from None
        except (OverflowError, ValueError, TypeError) as exc:
            raise SpecError(
                f"cannot evaluate constraint {self.expr!r}: {exc}") from None

        if not isinstance(result, bool):
            raise SpecError(
                f"constraint {self.expr!r} evaluates to a number, not a "
                "condition; write a comparison such as 'a <= a_max'")
        return result


# --------------------------------------------------------------------------- #
# Symbol table
# --------------------------------------------------------------------------- #

@dataclass
class Symbols:
    """
    Named values available to constraints: swept parameters plus constants.

    `constants` maps a name to either a float or an expression string. Strings are
    evaluated lazily, in declaration order, against the swept values of the
    configuration being tested. That is what lets a derived symbol such as
    `a_max` depend on the swept `ratio`.
    """

    constants: dict[str, float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in self.constants.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise SpecError(
                    f"constant name {name!r} is not a valid identifier")
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise SpecError(
                    f"constant {name!r} must be a number or an expression "
                    f"string, got {type(value).__name__}")
        # Literal numbers are normalised once so resolution only deals with
        # floats and strings.
        self.constants = {
            name: (float(value) if isinstance(value, (int, float)) else value)
            for name, value in self.constants.items()
        }

    def resolve(self, swept: Mapping[str, float]) -> dict[str, float]:
        """
        Build the full symbol scope for one configuration.

        Constants are resolved in declaration order, so each may use the swept
        parameters and every constant declared before it.
        """
        scope: dict[str, float] = dict(swept)
        for name, value in self.constants.items():
            if isinstance(value, str):
                result = evaluate(value, scope)
                if isinstance(result, bool) or not isinstance(result, (int, float)):
                    raise SpecError(
                        f"constant {name!r} does not evaluate to a number")
                scope[name] = float(result)
            else:
                scope[name] = value
        return scope

    def validate(self, parameter_names: list[str]) -> None:
        """
        Check every constant's expression against the names that exist.

        Only names are checked, not values: resolving with dummy numbers would
        report a spurious division by zero for a perfectly valid expression such
        as `1/(ratio - 1)` before the real sweep values are known.
        """
        available = set(parameter_names) | set(_CONSTANT_NAMES)
        for name, value in self.constants.items():
            if isinstance(value, str):
                _check_names(value, available, f"constant {name!r}")
            available.add(name)


def _referenced_names(expr: str) -> set[str]:
    """Names used by an expression, excluding known function names."""
    tree = ast.parse(expr, mode="eval")
    return {node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id not in _FUNCTIONS}


def referenced_names(expr: str) -> set[str]:
    """
    Public form of `_referenced_names`, for callers validating a constraint.

    Raises SpecError rather than SyntaxError, so a caller does not have to know
    which layer the parse failure came from.
    """
    try:
        return _referenced_names(expr)
    except SyntaxError as exc:
        raise SpecError(
            f"cannot parse {expr!r}: {exc.msg}") from None


def _check_names(expr: str, available: set[str], where: str) -> None:
    try:
        used = _referenced_names(expr)
    except SyntaxError as exc:
        raise SpecError(
            f"{where}: cannot parse {expr!r}: {exc.msg}") from None
    unknown = sorted(used - available - set(_CONSTANT_NAMES))
    if unknown:
        raise SpecError(
            f"{where}: unknown name(s) {', '.join(unknown)} in {expr!r}")


def check_name_clashes(parameter_names: list[str],
                       symbols: Symbols) -> None:
    """
    Refuse a constant that shadows a swept parameter.

    Both would resolve to the same name in the scope, and the swept value would
    silently win or lose depending on evaluation order. Refusing is the only
    honest option.
    """
    clash = sorted(set(parameter_names) & set(symbols.constants))
    if clash:
        raise SpecError(
            "constant names shadow swept parameters: " + ", ".join(clash))
