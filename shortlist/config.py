"""Configuration: non-secret values in config.yaml, credentials from the process.

The precedence chain is the one podcast-digest arrived at, and the ordering is
load-bearing rather than arbitrary:

    init args > environment > .env > console overrides > config.yaml > defaults

Console overrides sit *below* the environment on purpose. They are edited from a
browser; deployment topology — where the database is, which port to bind, which
LAN address the container has — comes from the environment and must not be
displaceable by a form field. ``OVERRIDABLE_KEYS`` in ``overrides.py`` is the
allow-list that enforces the other half of that rule.

``extra="forbid"`` throughout: a typo'd key in config.yaml is a startup crash,
not a value that silently keeps its default for six months.
"""

from __future__ import annotations

import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from .llm_client import resolve as resolve_llm  # noqa: E402

DEFAULT_CONFIG_FILE: Final = "config.yaml"

#: Providers this app can search with, and the Settings field holding each key.
#: Drives both the runtime check and what the admin console reports, so the two
#: can never disagree about whether a provider is usable. Ported from
#: vault_ask/web.py, where the same pair of dicts serves the same purpose.
PROVIDER_KEYS: Final[dict[str, str | None]] = {
    "tavily": "tavily_api_key",
    "brave": "brave_api_key",
}

#: The env var to set for each, named in error messages so a rejected choice
#: tells you what to do about it instead of just refusing.
PROVIDER_ENV: Final[dict[str, str]] = {
    "tavily": "SHORTLIST_TAVILY_API_KEY",
    "brave": "SHORTLIST_BRAVE_API_KEY",
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class APIConfig(StrictModel):
    host: str = "0.0.0.0"  # noqa: S104 — a container binds all interfaces; the LAN address is the macvlan's
    # 8080 (podcast-digest, vault-ask) and 8090 (video-digest) are taken on this
    # NAS. Changing it means changing the Dockerfile EXPOSE and the deploy probe.
    #
    # The deployed container overrides this to 80 via SHORTLIST_API__PORT (see
    # docker-compose.yml) — every app behind Traefik's central login listens on
    # 80 internally, for housekeeping consistency, since Traefik already
    # abstracts the port away from anyone reaching it. This default stays
    # non-privileged so `uv run shortlist` still works unprivileged outside
    # Docker.
    port: int = Field(default=8095, ge=1, le=65535)


class LLMTier(StrictModel):
    """One rung of a fallback chain. `model` is a litellm model id."""

    model: str
    api_base: str | None = None
    max_tokens: int = Field(default=4096, ge=256, le=200_000)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class LLMConfig(StrictModel):
    #: Named chains, walked in order. `chat` drives the conversation; `extract`
    #: is the cheaper structured-output path for spec and offer extraction.
    chat: list[LLMTier] = Field(default_factory=list)
    extract: list[LLMTier] = Field(default_factory=list)
    #: Seconds an endpoint is skipped after failing. Process-local and
    #: deliberately unpersisted — a cooldown must never turn slow into
    #: unavailable across a restart.
    endpoint_cooldown_s: int = Field(default=60, ge=0, le=3600)
    request_timeout_s: float = Field(default=120.0, gt=0)

    @model_validator(mode="after")
    def _chains_non_empty(self) -> LLMConfig:
        for name in ("chat", "extract"):
            if not getattr(self, name):
                raise ValueError(f"llm.{name} must list at least one tier")
        return self


class SearchConfig(StrictModel):
    enabled: bool = True
    provider: Literal["tavily", "brave"] = "tavily"
    max_results: int = Field(default=8, ge=1, le=20)
    #: Tavily's `country` hint. Swedish availability is the whole point, so the
    #: default is not the provider's default.
    country: str = "sweden"
    timeout_s: float = Field(default=25.0, gt=0)

    #: A conversation cannot spend more than this in one turn, however many
    #: times the model asks. Exceeding it returns a refusal *to the model*,
    #: which then explains the limit in its reply — never a silent overspend.
    max_credits_per_turn: int = Field(default=12, ge=0)
    #: Tavily's free tier is 1000/month. The default leaves headroom; drop it to
    #: ~600 if this shares an account with vault-ask, which spends a credit per
    #: question and keeps no ledger of its own.
    monthly_credit_cap: int = Field(default=900, ge=0)
    #: Results are reused for this long. Re-running a query after editing one
    #: word of a brief must not re-spend the credit.
    cache_ttl_hours: int = Field(default=24 * 7, ge=0)


class FetchConfig(StrictModel):
    """Politeness and caps for our own fetching."""

    #: Honest, and self-identifying. A site that blocks this gets the
    #: search-snippet path; it does not get lied to.
    user_agent: str = (
        "shortlist/0.1 (+self-hosted personal shopping assistant; contact: local admin)"
    )
    timeout_s: float = Field(default=30.0, gt=0)
    max_page_bytes: int = Field(default=3_000_000, ge=10_000)
    #: Minimum gap between two requests to the same registrable domain.
    per_domain_interval_s: float = Field(default=2.0, ge=0)
    per_domain_burst: int = Field(default=2, ge=1)
    global_concurrency: int = Field(default=4, ge=1, le=32)
    #: A page that yields less than this much text and no JSON-LD Product is
    #: treated as a refusal rather than a success. Measured against real sites:
    #: webhallen.com answers HTTP 200 with an 80 KB JavaScript bundle, a
    #: `<div id="app">` and 44 characters of text. Reporting that as a good
    #: fetch is worse than reporting a 429 — the 429 at least says something is
    #: wrong.
    min_useful_chars: int = Field(default=400, ge=0)
    respect_robots: bool = True
    robots_ttl_hours: int = Field(default=24, ge=1)
    #: Consecutive 403/429/503 before a domain is put on ice, and the ceiling on
    #: the exponential backoff that follows.
    block_after_failures: int = Field(default=3, ge=1)
    max_cooldown_minutes: int = Field(default=360, ge=1)
    #: Cache lifetimes by the role a page was fetched for. An offer page is a
    #: price, which moves; a spec page is a datasheet, which does not.
    page_ttl_hours: dict[str, int] = Field(
        default_factory=lambda: {
            "offer": 6,
            "spec": 24 * 30,
            "review": 24 * 30,
            "roundup": 24 * 7,
            "unknown": 24,
        }
    )


class TrustConfig(StrictModel):
    """Domain → trust tier. Data, not code.

    This is what keeps the app category-agnostic: researching cars instead of
    headphones is a config edit adding blocket.se and bilweb.se, not a change to
    any module.
    """

    retailer_se: list[str] = Field(default_factory=list)
    aggregator: list[str] = Field(default_factory=list)
    review: list[str] = Field(default_factory=list)
    forum: list[str] = Field(default_factory=list)
    #: Weight applied to a value by the tier of the source it came from.
    tier_weight: dict[str, float] = Field(
        default_factory=lambda: {
            "manufacturer": 1.0,
            "retailer_se": 0.85,
            "aggregator": 0.85,
            "review": 0.70,
            "other": 0.45,
            "forum": 0.20,
        }
    )
    #: Aggregators are read as search results only — no public API, and the
    #: value is in the retailer pages they point at anyway.
    fetch_aggregators: bool = False


class DecideConfig(StrictModel):
    """Tuned thresholds. The model proposes; these decide."""

    unknown_policy: Literal["neutral", "pessimistic", "exclude"] = "neutral"
    #: Certainty multipliers. Because certainty divides out of the weighted
    #: mean's denominator, these redistribute weight rather than fake a value.
    certainty_stale: float = Field(default=0.5, ge=0, le=1)
    certainty_unknown: float = Field(default=0.5, ge=0, le=1)
    certainty_conflicting: float = Field(default=0.6, ge=0, le=1)
    certainty_low_trust: float = Field(default=0.7, ge=0, le=1)
    certainty_unverified: float = Field(default=0.4, ge=0, le=1)
    #: A value read out of a search engine's extract rather than off the page.
    #: Measured necessity: elgiganten.se, netonnet.se, inet.se, webhallen.com,
    #: power.se and sony.se all give an honest fetcher nothing, so for much of
    #: the Swedish market the extract is the only evidence there is. It is a
    #: fragment chosen by a third party, so it is worth less than the page —
    #: but far more than the gap it replaces.
    certainty_snippet: float = Field(default=0.55, ge=0, le=1)
    #: Below this coverage the score bar renders hatched. An unknown must never
    #: look like a win.
    min_coverage_warn: float = Field(default=0.6, ge=0, le=1)
    #: Score gap, as a fraction of the range, inside which ranks 1 and 2 are
    #: reported as too close to call rather than as a winner.
    tie_band: float = Field(default=0.03, ge=0, le=1)
    #: Outlier clamping, so one absurd value cannot flatten the field to
    #: nothing. Tukey fences from the middle of the distribution rather than a
    #: percentile trim — at five candidates a p95 interpolates into the outlier
    #: itself and barely helps. See decide/scoring.py::_range_for.
    outlier_min_n: int = Field(default=5, ge=2)
    outlier_iqr_k: float = Field(default=1.5, gt=0)
    #: Staleness thresholds in hours, by fact kind.
    stale_hours: dict[str, int] = Field(
        default_factory=lambda: {
            "price": 24,
            "availability": 24,
            "spec": 24 * 180,
            "judgement": 24 * 90,
        }
    )
    #: Past this, a price renders as "unknown — refresh" rather than as a number.
    price_unknown_hours: int = Field(default=24 * 14, ge=1)


class ChangesConfig(StrictModel):
    """The diff layer's one tunable.

    Empty by default *except* for scheduled price observations: appending a
    timestamped, sourced observation overwrites nothing, and gating it behind
    approval would mean the document is stale exactly whenever nobody has logged
    in. Set this to [] and even those wait for you.
    """

    auto_apply_kinds: list[str] = Field(default_factory=lambda: ["record_price"])
    #: How many pending changesets a decision may accumulate before the
    #: assistant is told to stop proposing and ask for a decision.
    max_pending: int = Field(default=10, ge=1)


class AgentConfig(StrictModel):
    #: Tool-call round trips allowed in one turn before the loop is cut off and
    #: the model is asked to answer with what it has.
    max_tool_iterations: int = Field(default=12, ge=1, le=50)
    #: Give up on tools once this many calls have thrown in one turn, or once
    #: any single tool has thrown this many times. An iteration cap alone does
    #: not stop a model re-sending the whole document to something that is
    #: broken: measured at 14 retries and about $0.30 for one turn against a
    #: tool that could never have succeeded.
    max_tool_failures: int = Field(default=3, ge=1)
    max_failures_per_tool: int = Field(default=2, ge=1)
    #: Turns kept verbatim; older ones are folded into a rolling summary.
    verbatim_turns: int = Field(default=12, ge=2)
    #: Thread token budget above which the summariser runs.
    summarize_above_tokens: int = Field(default=24_000, ge=1000)


class SchedulerConfig(StrictModel):
    enabled: bool = True
    timezone: str = "Europe/Stockholm"
    #: Re-check stored offer URLs. Costs no search credits.
    price_refresh_cron: str = "0 6 * * *"
    cache_sweep_cron: str = "30 4 * * *"
    run_on_startup: bool = False


class LoggingConfig(StrictModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # Not `json`: that name shadows BaseModel.json and pydantic warns about it.
    json_logs: bool = True


class ProfileSeedItem(StrictModel):
    key: str
    label: str
    description: str = ""
    kind: Literal["value", "brand", "ecosystem", "budget", "constraint"] = "value"
    stance: Literal["like", "dislike", "require", "avoid", "neutral"] = "neutral"
    weight: int = Field(default=5, ge=0, le=10)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SHORTLIST_",
        env_nested_delimiter="__",
        extra="forbid",
        env_file=".env",
        env_file_encoding="utf-8",
        # One .env is shared with docker-compose, which needs its own
        # non-prefixed vars. Without this the dotenv source passes those through
        # and extra="forbid" rejects them, so a correctly-filled .env would
        # refuse to boot.
        dotenv_filtering="match_prefix",
    )

    data_dir: Path = Path("data")
    api: APIConfig = Field(default_factory=APIConfig)
    llm: LLMConfig
    search: SearchConfig = Field(default_factory=SearchConfig)
    fetch: FetchConfig = Field(default_factory=FetchConfig)
    trust: TrustConfig = Field(default_factory=TrustConfig)
    decide: DecideConfig = Field(default_factory=DecideConfig)
    changes: ChangesConfig = Field(default_factory=ChangesConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    #: Written into `profile_prefs` on first boot only. After that the database
    #: is the record — the profile is browser-edited and must survive a deploy
    #: that ships a new config.yaml.
    profile_seed: list[ProfileSeedItem] = Field(default_factory=list)

    # --- Secrets: environment only, never YAML, never logged ----------------
    tavily_api_key: SecretStr | None = None
    brave_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "shortlist.db"

    def provider_key(self, provider: str) -> str | None:
        """The configured API key for ``provider``, or None if it has none."""
        field = PROVIDER_KEYS.get(provider)
        if field is None:
            return None
        secret: SecretStr | None = getattr(self, field, None)
        return secret.get_secret_value() if secret else None

    def provider_available(self, provider: str) -> bool:
        """Whether ``provider`` could actually run right now.

        Used by the admin API to reject a selection that would silently return
        no results, and by the search layer to refuse rather than call an API
        that will 401.
        """
        return provider in PROVIDER_KEYS and bool(self.provider_key(provider))

    @field_validator("profile_seed")
    @classmethod
    def _unique_seed_keys(cls, v: list[ProfileSeedItem]) -> list[ProfileSeedItem]:
        dupes = sorted({k for k, n in Counter(i.key for i in v).items() if n > 1})
        if dupes:
            raise ValueError(f"duplicate profile_seed key(s): {', '.join(dupes)}")
        return v

    @property
    def search_warning(self) -> str | None:
        """A selected provider with no key, described, or None if all is well.

        A warning rather than a startup failure: the conversation and the
        document are perfectly usable while search is unavailable, so refusing
        to boot over a missing key would turn a degraded mode into an outage.
        Surfaced by /healthz and the admin page.
        """
        if not self.search.enabled or self.provider_available(self.search.provider):
            return None
        env = PROVIDER_ENV.get(self.search.provider, "its API key")
        return (
            f"search.provider is {self.search.provider!r} but {env} is unset — "
            "web search will return nothing until it is set"
        )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # init > env > .env > LLM manager > console overrides > config.yaml > defaults.
        # See the module docstring for why overrides rank below the environment.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _ManagerSource(settings_cls),
            _OverridesSource(settings_cls, _active_overrides),
            _YamlSource(settings_cls, _active_yaml_path),
            file_secret_settings,
        )


def _yaml_settings(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("rb") as fh:
        loaded = yaml.safe_load(fh)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: top level of the config file must be a mapping")
    return loaded


class _YamlSource(PydanticBaseSettingsSource):
    """Feeds config.yaml into the settings chain below the environment."""

    def __init__(self, settings_cls: type[BaseSettings], path: Path) -> None:
        super().__init__(settings_cls)
        self._path = path

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        raise NotImplementedError  # the whole document is supplied via __call__

    def __call__(self) -> dict[str, Any]:
        return _yaml_settings(self._path)


class _ManagerSource(PydanticBaseSettingsSource):
    """The homelab LLM manager's chains for `llm.chat` and `llm.extract`, ranked
    below the environment and above the console's overrides: one edit there moves
    every app doing the same kind of work.

    Lists replace rather than merge (see overrides.py), so each entry is rebuilt
    whole from the manager's chain: litellm id, plus `max_tokens` / `temperature`
    from the step's `params`, and the LLMTier defaults for anything it omits.
    Unreachable manager: its last answer from disk; never answered: nothing, and
    config.yaml (or the console's override) stands. Applies at restart.
    """

    TASKS = {"chat": "chat", "extract": "extract"}
    PROVIDERS = frozenset({"openrouter", "mistral", "ollama"})

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        raise NotImplementedError

    def __call__(self) -> dict[str, Any]:
        cache_dir = os.environ.get("LLM_MANAGER_CACHE_DIR") or os.environ.get("SHORTLIST_DATA_DIR", "/data")
        chains: dict[str, list[dict[str, Any]]] = {}
        for chain_name, task in self.TASKS.items():
            answer = resolve_llm("shortlist", task, cache_dir)
            tiers = []
            for step in (answer or {}).get("chain", []):
                if step.get("provider") in self.PROVIDERS and step.get("model"):
                    params = step.get("params") or {}
                    tiers.append({"model": f"{step['provider']}/{step['model']}",
                                  **{k: params[k] for k in ("max_tokens", "temperature") if k in params}})
            if tiers:
                chains[chain_name] = tiers
        return {"llm": chains} if chains else {}


class _OverridesSource(PydanticBaseSettingsSource):
    """Feeds the console-editable overrides in below environment variables.

    A *source* rather than init kwargs, so pydantic-settings deep-merges it: a
    partial override changes only the keys it names, instead of resetting its
    siblings to field defaults, and the environment still wins over it.
    """

    def __init__(self, settings_cls: type[BaseSettings], overrides: dict[str, Any]) -> None:
        super().__init__(settings_cls)
        self._overrides = overrides

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        raise NotImplementedError

    def __call__(self) -> dict[str, Any]:
        return dict(self._overrides)


_active_yaml_path: Path = Path(DEFAULT_CONFIG_FILE)
_active_overrides: dict[str, Any] = {}


def load_settings(
    config_file: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    """Build Settings from ``config_file`` (default: $SHORTLIST_CONFIG_FILE)."""
    global _active_yaml_path, _active_overrides
    _active_yaml_path = Path(
        config_file or os.environ.get("SHORTLIST_CONFIG_FILE", DEFAULT_CONFIG_FILE)
    )
    _active_overrides = overrides or {}
    # No init kwargs: overrides are a source, ranked below the environment.
    # Passing them here would put them above it again.
    return Settings()


def booted_settings() -> Settings:
    """Settings as a *running deployment* should see them: file, environment,
    and the overrides the admin console has stored.

    Two passes, because the overrides file lives beside the database and the
    environment is what decides where that is. Every path that starts a real
    server goes through here. It used to be inline in `create_app`, which meant
    the container — which builds its settings in `main.py` and passes them in —
    took the other branch and silently ignored every override ever saved. The
    console said "waiting for a restart" and the restart changed nothing.
    """
    from . import overrides  # local: overrides imports logging, not config

    cfg = load_settings()
    stored = overrides.load(cfg.data_dir)
    if not stored:
        return cfg
    return load_settings(overrides=stored)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (used by FastAPI dependencies)."""
    return load_settings()
