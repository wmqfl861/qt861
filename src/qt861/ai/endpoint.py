"""Where the model calls go: Anthropic by default, or another service that speaks the
Anthropic Messages protocol, such as Zhipu's GLM models. Set by environment variables
(in the environment or in ``<data>/.env``):

``QT861_AI_BASE_URL``
    the service's base URL, for example ``https://open.bigmodel.cn/api/anthropic``.
    Unset: Anthropic.
``QT861_AI_API_KEY``
    the key for that service. Required with ``QT861_AI_BASE_URL``: an Anthropic key is
    never sent to another service. Without a base URL it replaces ``ANTHROPIC_API_KEY``.
``QT861_AI_MODEL``
    the model for every live role (extraction, decisions, threads), for example
    ``glm-5.4``. Unset: the per-role models in ``settings.yaml``.
``QT861_AI_EFFORT``
    the effort (depth of thinking) for every live role: ``low``, ``medium``, ``high``,
    ``xhigh`` or ``max``. Unset: the per-role efforts in ``settings.yaml``.

A model is only ever sent to its own provider: another service may answer a request
for ``claude-...`` with one of its own models under that name, which would put the wrong
prices in the spending caps and the wrong training cutoff in a replay's clean window.
That service has no Message Batches API either, so batch runs fall back to direct calls.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from .models import model_info

EFFORTS = ("low", "medium", "high", "xhigh", "max")
VARIABLES = ("QT861_AI_BASE_URL", "QT861_AI_API_KEY", "QT861_AI_MODEL", "QT861_AI_EFFORT")


@dataclass(frozen=True)
class Endpoint:
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    effort: str | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Endpoint:
        env = os.environ if environ is None else environ

        def value(name: str) -> str | None:
            return (env.get(name) or "").strip() or None

        base_url, model, effort = value("QT861_AI_BASE_URL"), value("QT861_AI_MODEL"), value("QT861_AI_EFFORT")
        return cls(base_url=base_url.rstrip("/") if base_url else None, api_key=value("QT861_AI_API_KEY"),
                   model=model.lower() if model else None, effort=effort.lower() if effort else None)

    @property
    def host(self) -> str:
        return (urlsplit(self.base_url).hostname or self.base_url) if self.base_url else "api.anthropic.com"

    @property
    def is_anthropic(self) -> bool:
        return self.host == "anthropic.com" or self.host.endswith(".anthropic.com")

    @property
    def supports_batches(self) -> bool:
        return self.is_anthropic

    def problems(self) -> list[str]:
        """What keeps the configuration from working (empty when it is fine)."""
        out = []
        if self.base_url and urlsplit(self.base_url).scheme != "https":
            out.append(f"QT861_AI_BASE_URL must start with https:// (it is {self.base_url!r})")
        if not self.is_anthropic and not self.api_key:
            out.append(f"QT861_AI_API_KEY is not set: it holds the key for {self.host} "
                       "(an Anthropic key is never sent to another service)")
        if self.effort and self.effort not in EFFORTS:
            out.append(f"QT861_AI_EFFORT={self.effort!r} is not one of {', '.join(EFFORTS)}")
        if self.model:
            problem = self.model_problem(self.model)
            if problem:
                out.append(f"QT861_AI_MODEL: {problem}")
        return out

    def model_problem(self, model: str) -> str | None:
        """Why ``model`` cannot be sent to this endpoint, or None."""
        try:
            info = model_info(model)
        except KeyError as exc:
            return str(exc).strip("'\"")
        if info.provider == "anthropic" and not self.is_anthropic:
            return (f"{model} is a Claude model and QT861_AI_BASE_URL points to {self.host}, which would "
                    "answer with another model under that name: set QT861_AI_MODEL to one of its models, "
                    "or unset QT861_AI_BASE_URL")
        if info.provider != "anthropic" and self.is_anthropic:
            return f"{model} is served by {info.provider}: set QT861_AI_BASE_URL to its endpoint"
        return None

    def refusal(self, models) -> str | None:
        """The first reason not to send requests for ``models`` here, or None."""
        problems = [p for p in self.problems() if not p.startswith("QT861_AI_MODEL:")]
        problems += [p for p in (self.model_problem(m) for m in sorted(set(models))) if p]
        return "; ".join(problems) if problems else None

    def describe(self) -> str:
        where = self.base_url or "Anthropic (api.anthropic.com)"
        return f"model calls go to {where}"
