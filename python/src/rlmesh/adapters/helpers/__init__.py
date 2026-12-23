"""Internal adapter helpers."""

from __future__ import annotations


def render_placement(segments: tuple[str | int, ...]) -> str:
    """Render a tree position as the native ``NodePath`` does.

    Keys are not escaped, so one with a ``.`` or ``[`` renders like the nested path it
    spells; :meth:`Adapter.serve_route` refuses such a collision.
    """
    if not segments:
        return "<root>"
    out = ""
    for position, segment in enumerate(segments):
        if isinstance(segment, int):
            out += f"[{segment}]"
        else:
            out += ("." if position > 0 else "") + segment
    return out
