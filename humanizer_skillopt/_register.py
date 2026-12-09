"""Add the humanizer_id environment to SkillOpt's adapter registry."""
from __future__ import annotations

from . import ENV_NAME


def patch(module) -> None:
    """Wrap ``module._register_builtins`` so it also registers our adapter.

    Works for both ``scripts.train`` and ``scripts.eval_only``, which keep
    their own registry and call ``_register_builtins()`` inside
    ``get_adapter()``.
    """
    original = module._register_builtins
    if getattr(original, "_humanizer_patched", False):
        return

    def _register_builtins() -> None:
        original()
        from .adapter import HumanizerAdapter

        module._ENV_REGISTRY[ENV_NAME] = HumanizerAdapter

    _register_builtins._humanizer_patched = True  # type: ignore[attr-defined]
    module._register_builtins = _register_builtins
