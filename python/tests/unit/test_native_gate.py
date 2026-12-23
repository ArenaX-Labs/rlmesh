"""The text of a Python error may run a user's ``__str__``, so it is made through the gate.

Clippy cannot forbid ``to_string`` for one type, so this reads the source.
"""

from __future__ import annotations

import re
from pathlib import Path

NATIVE = Path(__file__).parents[2] / "native" / "src"
CALL = re.compile(r"gate::(?:try_)?attach\(")
#: A parenthesis, or what may hold one that counts for nothing.
TOKEN = re.compile(
    r'//[^\n]*|r(#+)".*?"\1|"(?:\\.|[^"\\])*"|' + r"'(?:\\.|[^\\'])'|[()]", re.DOTALL
)
METHOD = re.compile(r"(?:\s|//[^\n]*\n)*\.\w+(?:::<[^(]*>)?\(")


def _end(source: str, opening: int) -> int:
    """The index after the parenthesis that closes the one at ``opening``."""
    depth = 0
    for part in TOKEN.finditer(source, opening):
        depth += {"(": 1, ")": -1}.get(part[0], 0)
        if depth == 0:
            return part.end()
    raise AssertionError("an unclosed call")


def _texts_outside_the_gate(source: str) -> list[str]:
    found: list[str] = []
    for call in CALL.finditer(source):
        end = _end(source, call.end() - 1)
        while method := METHOD.match(source, end):
            start, end = method.end(), _end(source, method.end() - 1)
            argument = source[start : end - 1]
            if (closure := re.match(r"\s*\|(\w+)\|", argument)) and re.search(
                rf"\b{closure[1]}\.to_string\(\)|\{{{closure[1]}(?::[^}}]*)?\}}|%{closure[1]}\b",
                argument,
            ):
                line = source.count("\n", 0, start) + 1
                found.append(f"{line}: {' '.join(argument.split())}")
    return found


def test_the_text_of_a_python_error_is_made_through_the_gate() -> None:
    for bad in (
        "gate::attach(|py| f(py)).map_err(|err| E::new(err.to_string()))",
        'gate::attach(|py| f(")"))\n  .map(Some)\n  .map_err(|e| format!("{e}"))',
        "gate::attach(|py| f(py))\n  // Why.\n  .map_err(|err| E::new(err.to_string()))",
    ):
        assert _texts_outside_the_gate(bad), bad
    found = {
        str(path.relative_to(NATIVE)): texts
        for path in sorted(NATIVE.rglob("*.rs"))
        if not str(path.relative_to(NATIVE)).startswith("session")
        and (texts := _texts_outside_the_gate(path.read_text()))
    }
    assert not found, "use crate::types::py_err_shown"
