"""Command groups added after the first phase: market, ai, backtest and run.

Each group lives in its own module, which exposes ``register(groups)``; importing this
module adds them to ``cli._EXTRA_GROUPS`` once.
"""

from __future__ import annotations

import importlib

from . import cli

#: Modules that define a command group, in the order they appear in ``--help``.
GROUP_MODULES: tuple[str, ...] = ("qt861.market.cli", "qt861.ai.cli", "qt861.backtest.cli", "qt861.ops.cli")


def _register_all() -> None:
    if getattr(cli, "_extra_groups_loaded", False):
        return
    for name in GROUP_MODULES:
        cli._EXTRA_GROUPS.append(importlib.import_module(name).register)
    cli._extra_groups_loaded = True


_register_all()
