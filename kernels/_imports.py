"""Optional dependency helpers for CUDA-only kernel modules."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import Any


@dataclass(frozen=True)
class OptionalModule:
    """Lazy optional import result with an actionable error message."""

    name: str
    module: ModuleType | None
    error: BaseException | None

    @property
    def available(self) -> bool:
        return self.module is not None

    def require(self) -> ModuleType:
        if self.module is None:
            raise RuntimeError(
                f"{self.name} is required for this path. Install the pinned "
                "requirements in a Python 3.11 CUDA environment."
            ) from self.error
        return self.module


def optional_import(name: str) -> OptionalModule:
    try:
        return OptionalModule(name=name, module=import_module(name), error=None)
    except BaseException as exc:  # pragma: no cover - exercised by no-dep smoke tests
        return OptionalModule(name=name, module=None, error=exc)


def has_cuda(torch_module: Any) -> bool:
    return bool(
        torch_module is not None
        and hasattr(torch_module, "cuda")
        and torch_module.cuda.is_available()
    )
