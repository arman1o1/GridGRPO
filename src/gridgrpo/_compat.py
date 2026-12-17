"""Shared runtime compatibility helpers for CLI and Transformers/TRL versions."""

from __future__ import annotations

import sys
from typing import Any


def configure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 with replacement on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def parse_major_minor(version_str: str) -> tuple[int, int]:
    """Parse ``(major, minor)`` integers from a PEP 440 version string."""
    parts: list[int] = []
    for token in version_str.split(".", 2)[:2]:
        digits = "".join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 2:
        parts.append(0)
    return (parts[0], parts[1])


def resolve_model_dtype_kwarg(transformers_version: str) -> str:
    """Return ``'dtype'`` for Transformers >= 4.56, else legacy ``'torch_dtype'``."""
    return "dtype" if parse_major_minor(transformers_version) >= (4, 56) else "torch_dtype"


def resolve_compute_dtype(torch_module: Any) -> tuple[bool, bool, Any]:
    """Determine ``(use_cuda, use_bf16, compute_dtype)`` from the current device."""
    use_cuda = bool(torch_module.cuda.is_available())
    use_bf16 = bool(use_cuda and torch_module.cuda.is_bf16_supported())
    compute_dtype = (
        torch_module.bfloat16
        if use_bf16
        else (torch_module.float16 if use_cuda else torch_module.float32)
    )
    return use_cuda, use_bf16, compute_dtype
