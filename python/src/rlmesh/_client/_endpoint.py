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


def check_address(where: str, address: str) -> None:
    """Refuse what is no address; a lone ``host:port`` is expanded first."""
    from .._load_native import load_native

    why = cast("str | None", load_native("refused_address")(address, "env"))
    if why is not None:
        raise ValueError(f"{where}: {why}")


def normalize_bind_address(address: str | None = None) -> str:
    address = ":0/env" if address is None else address
    if not address:
        raise ValueError("address cannot be empty")
    address = env_address(address)
    check_address("EnvServer", address)
    return address


def normalize_connect_address(address: str | None = None) -> str:
    from .._load_native import load_native

    return cast("str", load_native("normalize_connect_address")(address))


__all__ = [
    "check_address",
    "env_address",
    "normalize_bind_address",
    "normalize_connect_address",
]
