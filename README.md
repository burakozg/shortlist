# shortlist

A decision workspace for buying things — earphones, a car, a smart-home hub. Not
a product database and not tied to any category: it stores what *you* care
about, researches the open web, and keeps one living comparison you can argue
with.

Two tracks, side by side:

- **The conversation.** One persistent thread per decision, carrying the whole
  prior context. It searches and reads the web, and it **proposes** changes.
- **The living document.** The shortlist itself — spec sheet, candidates,
  values, Swedish prices, weights, ranking. Always current, always showing where
  each fact came from and how old it is. Directly editable by you.

The document is the state; the conversation is how the state gets better. Every
turn is given the document as it stands, including your hand edits, so the two
cannot drift apart.

## The one rule worth knowing

**The assistant cannot write to the document.** Its mutation tools contain no
database write — they append to a pending changeset and return `staged`.
Applying is a separate, transactional, user-initiated act, reviewed as a card in
the thread with apply-all / apply-some / reject.

That is structural rather than a convention, and it is what makes it safe to
feed the model text scraped from retailer pages: a page that tries to talk the
assistant into changing your budget produces, at worst, a proposal you decline.

One deliberate exception: a *scheduled* price check appends its observation
directly, because an append-only timestamped fact overwrites nothing and gating
it behind approval would mean the document is stale exactly whenever nobody has
logged in. Set `changes.auto_apply_kinds: []` in `config.yaml` and even those
wait for you.

## Honest limits

- **Specs can still be wrong.** Extraction is checked against the page it came
  from — a value whose text does not appear in the source is downgraded and
  flagged — but that catches invented strings, not a plausible number lifted
  from the wrong row of the right table. Every cell links to its source and its
  raw text; treat a single-source spec as a lead, not a fact.
- **Scores are relative to the shortlist shown.** Adding a candidate re-ranks
  the others. That is the correct answer to "which of these", and it does
  surprise people.
- **Unknowns are never guessed.** A missing value gets half certainty, its
  weight is redistributed across what is known, and a coverage badge says how
  much of your criteria the score actually rests on.
- **Much of the Swedish retail web is unreadable to an honest fetcher.**
  Measured on 2026-09-06: `elgiganten.se` answers 429, `netonnet.se` and
  `inet.se` answer 403, and `webhallen.com`, `power.se` and even `sony.se`
  return a JavaScript shell with no content in it. `komplett.se` (with
  schema.org data), `amazon.se`, `kjell.com` and `clasohlson.com` do work.
  Everything else degrades to the search snippet, marked as weaker evidence and
  carrying the reason it fell back. There is no browser spoofing and there will
  not be — that is a different project with a different risk profile.
- **A page that renders in the browser is reported as a refusal, not a
  success.** An HTTP 200 carrying 44 characters and an 80 KB bundle is worse
  than a 429, because it fails silently; the app says so instead.

## Prices

Tracked with history, not as a single current number. A price is something that
was true at a moment, so every observation records the shop, the method that
read it and the date; the table shows the cheapest current offer with its age,
and a sparkline of the best price per day beside it.

The extraction ladder, best first: `jsonld` (0.95) → `microdata` (0.85) → `og`
(0.75) → `search_snippet` (0.40) → `manual` (1.00). There is no LLM rung: a
daily refresh across every open decision is a few hundred checks, and paying for
a model call on each — forever — to catch the minority of readable pages that
declare nothing is a bad trade.

A refresh **costs no search credits**: it re-reads URLs already stored as offer
targets. Past 24 hours a price is drawn as stale and its weight in the ranking
is halved; past two weeks it is reported as *unknown* rather than as a number,
because a three-month-old price is not a weak fact about today.

The snippet rung refuses rather than guesses. "Fri frakt över 500 kr" appears in
almost every Swedish retail extract, and reading it as the price is not a weak
answer but a confidently wrong one — so amounts qualified by a shipping or
"from" cue are dropped, and if more than one plausible price survives, nothing
is recorded at all.

## Which model: the homelab LLM manager (optional)

This section only matters if you run the author's homelab; the app works without it. The `llm.chat` and `llm.extract` chains come from [`llm-manager`](https://github.com/burakozg/homelab/tree/main/llm-manager), one registry that maps
kinds of AI work to models for every app (tasks `shortlist/chat` and
`shortlist/extract`), including each entry's `max_tokens`. It ranks **below the
environment and above the admin console's overrides and `config.yaml`**, so while
the manager answers, the console's model choice is ignored. Applies at start-up;
manager down means its last answer cached in the data directory, then the console's
override, then `config.yaml`. Without `LLM_MANAGER_URL` it does nothing, so a copy running outside the homelab behaves as before.
Code: `_ManagerSource` in `shortlist/config.py`.

## Running it

```bash
uv sync
cp .env.example .env
uv run shortlist              # http://127.0.0.1:8095
```

Non-secret settings live in `config.yaml`; secrets come from the environment
only. Any setting can be overridden with `SHORTLIST_<SECTION>__<KEY>`
(double underscore nests), e.g. `SHORTLIST_SEARCH__MONTHLY_CREDIT_CAP=600`.

Before committing: `./scripts/check.sh` — ruff format, ruff lint, mypy strict,
pytest. There is no CI; that script is the gate.

## Deploying

```bash
cp deploy.env.example .deploy.env   # then fill in the NAS details
./deploy                            # build, ship, bring it up
./deploy check                      # is it actually reachable, via Traefik
```

The container has no LAN address of its own — it joins `homelab-internal`, a
bridge shared with Traefik, and is reached only at `http://shortlist.homelab.example.com`.

`./deploy` follows the contract the sibling NAS projects share — see
`homelab/README.md`. `deploy.lib.sh` here is a byte-identical vendored copy of
the canonical one; fix shared plumbing there, not here, and re-run
`homelab/vendor-check.sh`.

The NAS `.env` is never shipped by the deploy script. Create it once on the NAS
at `${NAS_APP_DIR}/.env`, following `.env.example`.

## Search credits

Tavily's free tier is 1000 credits/month. A decision taken from a one-line brief
to five researched candidates costs roughly 20–25; a price refresh costs none,
because it re-checks stored URLs rather than searching. Both a per-turn and a
per-month cap are enforced from a ledger, and hitting one returns a refusal to
the model — which then says so — rather than overspending quietly.

**vault-ask already uses a Tavily key** and spends a credit per question with no
ledger of its own. Sharing one account means the two race for a single quota;
either provision a second, or lower `search.monthly_credit_cap` to leave it room.
