"""Versioned prompt files.

Each file in ``ai/prompts/`` starts with a ``version:`` line. The stored prompt version is
that name plus a short hash of the text, so an edit that forgets to bump the name still
counts as a new version: prompts are parameters, and every change is recorded.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from importlib import resources


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str

    def render(self, **values: str) -> str:
        text = self.text
        for key, value in values.items():
            text = text.replace("{{" + key + "}}", value)
        return text


@cache
def load_prompt(name: str) -> Prompt:
    raw = resources.files("qt861.ai").joinpath("prompts", f"{name}.md").read_text(encoding="utf-8")
    first, _, body = raw.partition("\n")
    if not first.startswith("version:"):
        raise ValueError(f"prompt {name}: the first line must be 'version: <name>'")
    declared = first.split(":", 1)[1].strip()
    body = body.lstrip("\n")
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
    return Prompt(name=name, version=f"{declared}#{digest}", text=body)
