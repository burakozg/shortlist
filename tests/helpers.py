"""Test doubles.

`FakeLLM` substitutes at the `StructuredLLM` Protocol boundary rather than by
patching litellm. That is the whole reason the Protocol exists: the suite needs
no API key, no network, and no knowledge of how any provider's SDK is shaped.
"""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel

from shortlist.llm.base import CallMeta, LLMUnavailable, Reply, ToolCall

T = TypeVar("T", bound=BaseModel)


class FakeLLM:
    """Returns queued answers, or raises `LLMUnavailable` when it runs out."""

    def __init__(self, *answers: BaseModel, unavailable: bool = False) -> None:
        self._answers = list(answers)
        self._unavailable = unavailable
        #: Every call, for asserting on what the prompt actually contained.
        self.calls: list[dict[str, Any]] = []

    async def complete_structured(
        self,
        *,
        chain: str,
        system: str,
        user: str,
        response_model: type[T],
        prompt_version: str = "",
        decision_id: str | None = None,
    ) -> tuple[T, CallMeta]:
        self.calls.append({"chain": chain, "system": system, "user": user, "model": response_model})
        if self._unavailable or not self._answers:
            raise LLMUnavailable("no fake answer queued")
        answer = self._answers.pop(0)
        assert isinstance(answer, response_model), (
            f"queued a {type(answer).__name__} but {response_model.__name__} was asked for"
        )
        return answer, CallMeta(model="fake", prompt_version=prompt_version, latency_ms=1)


def product_page(
    *,
    name: str = "Sony WH-1000XM5",
    brand: str = "Sony",
    price: float | None = 3490.0,
    gtin: str = "4548736134621",
    battery: str = "30 h",
    weight: str = "250 g",
    extra_html: str = "",
) -> str:
    """A retailer page shaped like the real ones: JSON-LD plus a spec table."""
    offer = (
        f'"offers": {{"@type": "Offer", "price": "{price}", "priceCurrency": "SEK",'
        f' "availability": "https://schema.org/InStock",'
        f' "seller": {{"@type": "Organization", "name": "Webhallen"}}}},'
        if price is not None
        else ""
    )
    return f"""<!doctype html>
<html lang="sv"><head><title>{name} | Webhallen</title>
<script type="application/ld+json">
{{"@context": "https://schema.org", "@type": "Product", "name": "{name}",
  "brand": {{"@type": "Brand", "name": "{brand}"}}, "gtin13": "{gtin}",
  "image": "https://cdn.example.com/x.jpg", {offer}
  "description": "Trådlösa brusreducerande hörlurar"}}
</script></head>
<body>
<nav>Meny som inte är innehåll</nav>
<h1>{name}</h1>
<table>
  <tr><th>Speltid</th><td>{battery}</td></tr>
  <tr><th>Vikt</th><td>{weight}</td></tr>
  <tr><th>Anslutning</th><td>Bluetooth 5.2</td></tr>
</table>
{extra_html}
<footer>Fri frakt över 500 kr</footer>
</body></html>"""


class FakeChatLLM:
    """A scripted conversation. Each queued item is one model turn.

    A turn is either a string (prose, ending the loop) or a list of
    `(tool_name, arguments)` pairs (a tool request). Running out means the
    script was shorter than the loop, which is a test bug worth failing on
    rather than papering over.
    """

    def __init__(self, *turns: object) -> None:
        self._turns = list(turns)
        self.calls: list[list[dict[str, Any]]] = []

    async def complete_with_tools(
        self,
        *,
        chain: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> tuple[Reply, CallMeta]:
        self.calls.append(list(messages))
        if not self._turns:
            raise LLMUnavailable("the fake conversation ran out of scripted turns")
        step = self._turns.pop(0)
        meta = CallMeta(model="fake-chat", prompt_version="chat", latency_ms=1)
        if isinstance(step, str):
            return Reply(content=step), meta
        assert isinstance(step, list)
        calls = tuple(
            ToolCall(id=f"call_{index}", name=name, arguments=arguments)
            for index, (name, arguments) in enumerate(step)
        )
        return Reply(content="", tool_calls=calls), meta

    @property
    def last_prompt(self) -> str:
        """Every message of the most recent call, flattened, for asserting on."""
        return "\n".join(str(m.get("content") or "") for m in self.calls[-1])
