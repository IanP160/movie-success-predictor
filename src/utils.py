from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Union


JSONLike = Union[str, List[Dict[str, Any]], Dict[str, Any], None]


def safe_literal_eval(x: JSONLike) -> Optional[Union[List[Dict[str, Any]], Dict[str, Any]]]:
    """Safely parse a JSON-like string representation into Python objects.

    The TMDB CSV stores some fields as stringified lists/dicts.
    """
    if isinstance(x, (list, dict)):
        return x
    if x is None:
        return None
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError, TypeError):
        return None
