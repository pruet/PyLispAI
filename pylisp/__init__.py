"""PyLisp: sandboxed async S-expression evaluator for composable LLM agent plans."""

from .errors import (
    BudgetExceededError,
    LispArityError,
    LispError,
    LispSyntaxError,
    LispTypeError,
    PlanAssertionError,
    PolicyViolationError,
    SourceSpan,
    ToolExecutionError,
    UndefinedSymbolError,
)
from .lisp_eval import (
    DEFAULT_ALLOWED_EFFECTS,
    BudgetConfig,
    Evaluator,
    ValidationResult,
    eval_plan,
    eval_plan_sync,
    validate_plan,
)
from .parser import Keyword, Symbol, parse, parse_and_expand
from .primitives import (
    SPECIAL_FORMS,
    EffectTier,
    ToolRegistry,
    ToolSpec,
    register_default_primitives,
    register_workspace_tools,
)

__all__ = [
    "BudgetConfig",
    "BudgetExceededError",
    "DEFAULT_ALLOWED_EFFECTS",
    "EffectTier",
    "Evaluator",
    "Keyword",
    "LispArityError",
    "LispError",
    "LispSyntaxError",
    "LispTypeError",
    "PlanAssertionError",
    "PolicyViolationError",
    "SPECIAL_FORMS",
    "SourceSpan",
    "Symbol",
    "ToolExecutionError",
    "ToolRegistry",
    "ToolSpec",
    "UndefinedSymbolError",
    "ValidationResult",
    "eval_plan",
    "eval_plan_sync",
    "parse",
    "parse_and_expand",
    "register_default_primitives",
    "register_workspace_tools",
    "validate_plan",
]
