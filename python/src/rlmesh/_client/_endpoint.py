from __future__ import annotations

from typing import cast


def redact_address(address: str) -> str:
    """``address`` without its key, which is a credential."""
    before, sep, rest = address.partition("#")
    if not sep:
        return address
    slash = rest.find("/")
    return f"{before}#…{rest[slash:] if slash >= 0 else ''}"


def env_address(address: str) -> str:
    """A lone ``host:port`` is short for ``host:port/env``."""
    from .._load_native import load_native

    return cast("str", load_native("env_address")(address))


def normalize_bind_address(address: str | None = None) -> str:
    from .._upgrade import refuse_v1_address

    address = ":0/env" if address is None else address
    if not address:
        raise ValueError("address cannot be empty")
    address = env_address(address)
    refuse_v1_address("EnvServer", address)
    return address


def normalize_connect_address(address: str | None = None) -> str:
    from .._load_native import load_native

    return cast("str", load_native("normalize_connect_address")(address))


__all__ = ["env_address", "normalize_bind_address", "normalize_connect_address"]
