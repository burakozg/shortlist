"""The models offered in the admin console, and why these ones.

**Everything here routes through OpenRouter.** One account, one key, one bill,
and a fallback tier that is reachable without provisioning a second provider.

**Prices and ids verified against openrouter.ai/api/v1/models on 2026-09-06.**
Refresh quarterly. Do not trust a model's own memory for this: slugs change
(`claude-haiku-4.5` is a dot, not a dash, and the dash version fails at the
first call rather than at start-up), models are withdrawn, and prices move.

Two hard requirements to appear at all, both structural rather than matters of
taste:

* **Tool calling**, or the conversation cannot search, read or propose anything.
* **Structured output**, or extraction cannot return a spec sheet.

And two soft ones. The model has to read Swedish — retail pages, spec tables and
search extracts are all in it — which rules out the very small models regardless
of their benchmark scores. And a long context helps, because every turn carries
the whole document plus page excerpts.

**Open-weight models are marked.** They are still routed through OpenRouter
here, so the flag is not about self-hosting today; it is about whether a model
can be withdrawn from under you. Where one is offered its note says what it is
actually good for rather than pretending it matches the frontier — and the
honest caveat, for the cheaper ones, is that the quote check will catch more of
their mistakes, which is a real cost in unverified cells rather than in money.

The chains want different things, so they are listed separately. `chat` runs
once per turn and needs judgement; `extract` runs once per page and needs to be
boring, reliable and cheap, because a decision may extract a dozen times.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

#: When the prices and ids below were last checked against the live API.
VERIFIED_ON: Final = "2026-09-06"


@dataclass(frozen=True, slots=True)
class Model:
    """One offered model. `id` is what litellm is given, minus the prefix."""

    id: str
    label: str
    #: USD per million tokens, in and out.
    price_in: float
    price_out: float
    context: int
    note: str
    #: Weights published under a licence you could run yourself. Not a claim
    #: that you *should* — these still route through OpenRouter here — but it
    #: is the difference between a model that can be withdrawn from under you
    #: and one that cannot.
    open_weight: bool = False

    @property
    def litellm_id(self) -> str:
        return f"openrouter/{self.id}"

    @property
    def cost_hint(self) -> str:
        return f"${self.price_in:g}/${self.price_out:g} per M"


#: For the conversation. One call per turn plus one per tool round, so the cost
#: is real but bounded; judgement is what is being bought.
CHAT: Final[tuple[Model, ...]] = (
    Model(
        "anthropic/claude-sonnet-5",
        "Claude Sonnet 5",
        2.0,
        10.0,
        1_000_000,
        "The default. Best at holding a long decision in mind and at saying what it does not know.",
    ),
    Model(
        "anthropic/claude-opus-5",
        "Claude Opus 5",
        5.0,
        25.0,
        1_000_000,
        "Noticeably better judgement on a close call, and two and a half times "
        "the price. Worth it for a car, not for headphones.",
    ),
    Model(
        "anthropic/claude-haiku-4.5",
        "Claude Haiku 4.5",
        1.0,
        5.0,
        200_000,
        "Half the price of Sonnet and still careful about uncertainty. A good everyday choice.",
    ),
    Model(
        "google/gemini-2.5-pro",
        "Gemini 2.5 Pro",
        1.25,
        10.0,
        1_048_576,
        "Strong reasoning and very cheap on input, which suits a prompt that "
        "carries the whole document every turn.",
    ),
    Model(
        "google/gemini-2.5-flash",
        "Gemini 2.5 Flash",
        0.3,
        2.5,
        1_048_576,
        "A seventh of Sonnet's input price. Fine for a shortlist you are mostly curating yourself.",
    ),
    Model(
        "openai/gpt-5.6-luna",
        "GPT-5.6 Luna",
        0.2,
        1.2,
        1_050_000,
        "The cheapest of the capable tier. Worth trying if the bill matters more "
        "than the last few per cent of judgement.",
    ),
    # ── open weight ──────────────────────────────────────────────────────────
    Model(
        "moonshotai/kimi-k2.5",
        "Kimi K2.5",
        0.45,
        2.25,
        262_144,
        "The strongest open-weight model at tool loops specifically, which is "
        "most of what this conversation is. A fifth of Sonnet's price.",
        open_weight=True,
    ),
    Model(
        "qwen/qwen3.7-plus",
        "Qwen3.7 Plus",
        0.32,
        1.28,
        1_000_000,
        "Strong multilingual, which matters when half the evidence is Swedish, "
        "and a million tokens of context for a long decision.",
        open_weight=True,
    ),
    Model(
        "z-ai/glm-4.7-flash",
        "GLM-4.7 Flash",
        0.06,
        0.4,
        202_752,
        "A thirtieth of Sonnet's input price. Expect it to need more steering "
        "about what it does not know.",
        open_weight=True,
    ),
    Model(
        "openai/gpt-oss-120b",
        "GPT-OSS 120B",
        0.04,
        0.17,
        131_072,
        "Apache-2.0, and the cheapest thing here that still holds a tool loop "
        "together. Shortest context on this list.",
        open_weight=True,
    ),
)

#: For extraction. Runs once per page and returns a fixed schema, so this is
#: bought on price and reliability rather than on judgement.
EXTRACT: Final[tuple[Model, ...]] = (
    Model(
        "anthropic/claude-haiku-4.5",
        "Claude Haiku 4.5",
        1.0,
        5.0,
        200_000,
        "The default. The most reliable at quoting a page verbatim rather than "
        "paraphrasing it, which is what the quote check depends on.",
    ),
    Model(
        "google/gemini-2.5-flash",
        "Gemini 2.5 Flash",
        0.3,
        2.5,
        1_048_576,
        "A third of Haiku's price and handles Swedish spec tables well.",
    ),
    Model(
        "openai/gpt-5.6-luna",
        "GPT-5.6 Luna",
        0.2,
        1.2,
        1_050_000,
        "Cheap, long context, dependable structured output.",
    ),
    Model(
        "google/gemini-2.5-flash-lite",
        "Gemini 2.5 Flash Lite",
        0.1,
        0.4,
        1_048_576,
        "A tenth of Haiku. Expect more values to come back unverified — the "
        "quote check will catch them, which is rather the point.",
    ),
    # ── open weight ──────────────────────────────────────────────────────────
    Model(
        "mistralai/mistral-small-3.2-24b-instruct",
        "Mistral Small 3.2",
        0.07,
        0.2,
        131_072,
        "European and trained on European languages, so the best open bet for "
        "reading a Swedish spec table. A fourteenth of Haiku.",
        open_weight=True,
    ),
    Model(
        "qwen/qwen3.5-flash-02-23",
        "Qwen3.5 Flash",
        0.07,
        0.26,
        1_000_000,
        "Strong multilingual and a million tokens of context, for pages that "
        "arrive as one long wall of text.",
        open_weight=True,
    ),
    Model(
        "openai/gpt-oss-120b",
        "GPT-OSS 120B",
        0.04,
        0.17,
        131_072,
        "Apache-2.0 and reliable at returning the shape it was asked for, which "
        "is most of what extraction needs.",
        open_weight=True,
    ),
    Model(
        "deepseek/deepseek-v4-flash",
        "DeepSeek v4 Flash",
        0.08,
        0.16,
        1_048_576,
        "Very cheap with a huge context. Least tested here on Swedish, so watch "
        "the unverified count if you switch to it.",
        open_weight=True,
    ),
)

BY_CHAIN: Final[dict[str, tuple[Model, ...]]] = {"chat": CHAT, "extract": EXTRACT}


def options(chain: str) -> tuple[Model, ...]:
    return BY_CHAIN.get(chain, ())


def is_offered(chain: str, litellm_id: str) -> bool:
    """Whether the console is allowed to select this.

    An allow-list rather than free text: a typo'd slug is accepted by every
    validator here and then fails at the first real call, minutes later, looking
    like a provider outage.
    """
    return any(model.litellm_id == litellm_id for model in options(chain))


def default_chain(chain: str) -> list[dict[str, str]]:
    """Primary plus one fallback, as `config.llm.<chain>` wants it."""
    models = options(chain)
    return [{"model": model.litellm_id} for model in models[:2]]


#: Every model, by litellm id, for costing usage that has already happened.
#: A model removed from the offered lists stays here so old rows keep costing
#: correctly — a price that vanishes when you stop offering a model makes the
#: usage page quietly disagree with the bill.
ALL: Final[dict[str, Model]] = {
    model.litellm_id: model for models in (CHAT, EXTRACT) for model in models
}


def price(litellm_id: str) -> Model | None:
    return ALL.get(litellm_id)


def cost_of(litellm_id: str, input_tokens: int, output_tokens: int) -> float | None:
    """USD for one call, from the prices verified above.

    Computed here rather than trusted from what was recorded: litellm's own
    catalogue lags new OpenRouter ids by days and returns zero for the ones it
    does not know, which is indistinguishable from a call that was free.
    """
    model = ALL.get(litellm_id)
    if model is None:
        return None
    return (input_tokens * model.price_in + output_tokens * model.price_out) / 1_000_000
