"""The SQLite store: one file, WAL, raw sqlite3, no ORM.

The whole schema is one idempotent string run on every connect, plus a
forward-only migration table keyed by the version each step *produces*. `SCHEMA`
always creates a fresh database at `SCHEMA_VERSION`, so a new deployment runs no
migrations; an existing one runs every step above its stored version. Each step
must be re-runnable, because a crash between a step and its version stamp would
otherwise leave a database that can never be opened again.

Two shapes recur and are worth reading for before the tables themselves:

* **Every fact carries a source and a timestamp.** `sources` is the single
  provenance table; `spec_values`, `price_history` and `changes` all point at it.
  Nothing in the UI is meant to be unattributable.
* **Absence and unknown are different.** After extraction every
  (candidate, attribute) pair has a row. A missing row would make "we never
  looked" indistinguishable from "it does not apply", and only one of those is
  honest in a comparison table.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

SCHEMA = """
-- ═══ the person ═════════════════════════════════════════════════════════
CREATE TABLE IF NOT EXISTS profile (
  id INTEGER PRIMARY KEY CHECK (id = 1),      -- one person's app; enforced
  market TEXT NOT NULL DEFAULT 'SE',
  currency TEXT NOT NULL DEFAULT 'SEK',
  notes TEXT NOT NULL DEFAULT '',             -- free text, injected verbatim
  unknown_policy TEXT NOT NULL DEFAULT 'neutral'
    CHECK (unknown_policy IN ('neutral','pessimistic','exclude')),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

-- The {key,label,description,weight} shape podcast-digest keeps in
-- config.yaml's `interest_profile`, moved into the database: unlike an interest
-- profile these are edited from a browser and must survive a deploy that ships
-- a new config.yaml. config.yaml holds only the first-boot seed.
CREATE TABLE IF NOT EXISTS profile_prefs (
  key TEXT PRIMARY KEY,                       -- 'repairability', 'brand:sony'
  label TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  kind TEXT NOT NULL
    CHECK (kind IN ('value','brand','ecosystem','budget','constraint')),
  stance TEXT NOT NULL DEFAULT 'neutral'
    CHECK (stance IN ('like','dislike','require','avoid','neutral')),
  weight INTEGER NOT NULL DEFAULT 5 CHECK (weight BETWEEN 0 AND 10),
  active INTEGER NOT NULL DEFAULT 1,
  origin TEXT NOT NULL DEFAULT 'user'
    CHECK (origin IN ('user','seed','accepted_proposal')),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

-- Proposals the assistant makes about the standing profile. Never applied on
-- their own: see outcome_marks for why silence is not a signal.
CREATE TABLE IF NOT EXISTS profile_proposals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  key TEXT NOT NULL,
  proposed TEXT NOT NULL,                     -- JSON profile_prefs row
  rationale TEXT NOT NULL DEFAULT '',
  evidence TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending','accepted','rejected')),
  created_at TEXT NOT NULL,
  resolved_at TEXT
);

-- ═══ the decision ═══════════════════════════════════════════════════════
CREATE TABLE IF NOT EXISTS decisions (
  id TEXT PRIMARY KEY,                        -- slug + short hash, stable in URLs
  title TEXT NOT NULL,
  brief_text TEXT NOT NULL DEFAULT '',
  brief_hash TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'drafting'
    CHECK (status IN ('drafting','researching','comparing','decided','archived')),
  sheet_version INTEGER NOT NULL DEFAULT 1,
  -- Bumped by every applied changeset. A turn records the version it reasoned
  -- against, so a proposal reviewed later can say so instead of applying blind.
  document_version INTEGER NOT NULL DEFAULT 0,
  unknown_policy TEXT NOT NULL DEFAULT 'neutral'
    CHECK (unknown_policy IN ('neutral','pessimistic','exclude')),
  brand_domains TEXT NOT NULL DEFAULT '{}',   -- JSON {brand: domain}; feeds tier 1
  outcome TEXT CHECK (outcome IN ('bought','rejected_all','abandoned')),
  outcome_candidate_id INTEGER,
  outcome_note TEXT,
  decided_at TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_status ON decisions(status, updated_at);

-- ═══ Track A: the conversation ══════════════════════════════════════════
CREATE TABLE IF NOT EXISTS threads (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL,
  UNIQUE (decision_id)
);
CREATE TABLE IF NOT EXISTS turns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  thread_id INTEGER NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
  role TEXT NOT NULL CHECK (role IN ('user','assistant','tool')),
  content TEXT NOT NULL DEFAULT '',
  tool_calls_json TEXT NOT NULL DEFAULT '',
  document_version INTEGER NOT NULL DEFAULT 0,
  credits_spent INTEGER NOT NULL DEFAULT 0,
  tokens INTEGER,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_thread ON turns(thread_id, id);
CREATE TABLE IF NOT EXISTS thread_summaries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  thread_id INTEGER NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
  covers_through_turn_id INTEGER NOT NULL,
  summary TEXT NOT NULL,
  created_at TEXT NOT NULL
);

-- ═══ provenance: one table, every fact points at it ═════════════════════
CREATE TABLE IF NOT EXISTS sources (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  url TEXT NOT NULL,
  final_url TEXT,                             -- after net.py walked the redirects
  domain TEXT NOT NULL,                       -- registrable domain (eTLD+1)
  title TEXT NOT NULL DEFAULT '',
  role TEXT NOT NULL DEFAULT 'unknown'
    CHECK (role IN ('spec','offer','review','roundup','search_result','manual','unknown')),
  trust_tier INTEGER NOT NULL DEFAULT 4 CHECK (trust_tier BETWEEN 1 AND 5),
  http_status INTEGER,
  fetched_at TEXT,
  content_hash TEXT,
  snippet TEXT NOT NULL DEFAULT '',           -- all we have when a fetch is blocked
  blocked INTEGER NOT NULL DEFAULT 0,
  -- Why a fetch did not happen, in words: 'elgiganten.se answered HTTP 429',
  -- 'robots.txt disallows this path'. Rendered next to any cell that fell back
  -- to a search snippet, so a weaker value explains itself.
  note TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  UNIQUE (decision_id, url)
);
CREATE INDEX IF NOT EXISTS idx_sources_domain ON sources(domain);

-- ═══ the spec sheet — the only taxonomy, and it is data ═════════════════
CREATE TABLE IF NOT EXISTS spec_attributes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  key TEXT NOT NULL,                          -- snake_case, stable
  label TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  datatype TEXT NOT NULL
    CHECK (datatype IN ('number','integer','boolean','enum','text')),
  unit TEXT,                                  -- canonical unit symbol, or NULL
  -- The physical dimension, NOT the product category. This is what lets
  -- "1.5 kg" become "1500 g" without the app ever knowing what a laptop is.
  dimension TEXT NOT NULL DEFAULT 'none',
  direction TEXT NOT NULL DEFAULT 'none'
    CHECK (direction IN ('higher_better','lower_better','target','none')),
  enum_values TEXT,                           -- JSON list
  extraction_hint TEXT NOT NULL DEFAULT '',
  sheet_version INTEGER NOT NULL DEFAULT 1,
  added_by TEXT NOT NULL DEFAULT 'initial'
    CHECK (added_by IN ('initial','llm_amendment','user')),
  active INTEGER NOT NULL DEFAULT 1,
  sort_order INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  UNIQUE (decision_id, key)
);

-- ═══ candidates ═════════════════════════════════════════════════════════
CREATE TABLE IF NOT EXISTS candidates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  brand TEXT NOT NULL DEFAULT '',
  model TEXT NOT NULL,
  variant TEXT NOT NULL DEFAULT '',           -- colour/storage, split by identity.py
  -- brand_slug + "/" + model_slug. The dedup key; deliberately not unique,
  -- because a merge proposal may sit unresolved with two rows sharing one key.
  identity_key TEXT NOT NULL,
  gtin TEXT,                                  -- from JSON-LD; an exact match is decisive
  mpn TEXT,
  manufacturer_url TEXT,
  image_url TEXT,
  status TEXT NOT NULL DEFAULT 'proposed'
    CHECK (status IN ('proposed','accepted','rejected','pinned','merged')),
  merged_into INTEGER REFERENCES candidates(id),
  origin TEXT NOT NULL DEFAULT 'llm'
    CHECK (origin IN ('llm','user_name','user_url')),
  rationale TEXT NOT NULL DEFAULT '',         -- why it was proposed
  reject_reason TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_candidates_decision ON candidates(decision_id, status);
CREATE INDEX IF NOT EXISTS idx_candidates_identity ON candidates(decision_id, identity_key);
CREATE UNIQUE INDEX IF NOT EXISTS idx_candidates_gtin
  ON candidates(decision_id, gtin) WHERE gtin IS NOT NULL;

-- Fuzzy match in [0.85, 0.92) asks rather than merges. Merging "Pro" into
-- "Pro Max" on a string ratio destroys the comparison and is invisible after.
CREATE TABLE IF NOT EXISTS merge_proposals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  left_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
  right_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
  similarity REAL NOT NULL,
  reason TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending','merged','kept_separate')),
  created_at TEXT NOT NULL,
  UNIQUE (left_id, right_id)
);

-- A later candidate had an attribute the sheet lacks. Queued, never
-- auto-applied: an auto-growing sheet becomes 60 columns where 50 hold one
-- value each, and every added column dilutes the weight normalisation.
CREATE TABLE IF NOT EXISTS spec_attribute_proposals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
  proposed TEXT NOT NULL,                     -- JSON attribute definition
  evidence TEXT NOT NULL DEFAULT '',          -- the page text that motivated it
  source_id INTEGER REFERENCES sources(id),
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending','accepted','rejected')),
  created_at TEXT NOT NULL,
  resolved_at TEXT
);

-- ═══ the brief: weighted criteria and hard constraints ══════════════════
CREATE TABLE IF NOT EXISTS criteria (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  key TEXT NOT NULL,
  label TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  -- 'price' reads price_history, which is why price is not on the spec sheet:
  -- it has its own refresh cadence, its own history, and one value per
  -- retailer. 'judgement' is scored 0-10 by the model against cited evidence.
  kind TEXT NOT NULL DEFAULT 'attribute'
    CHECK (kind IN ('attribute','judgement','price')),
  attribute_key TEXT,                         -- when kind='attribute'
  direction TEXT NOT NULL DEFAULT 'higher_better'
    CHECK (direction IN ('higher_better','lower_better','target','preferred_order','match')),
  target_value REAL,
  tolerance REAL,
  preferred_order TEXT,                       -- JSON list, for enum criteria
  weight INTEGER NOT NULL DEFAULT 5 CHECK (weight BETWEEN 0 AND 10),
  origin TEXT NOT NULL DEFAULT 'llm' CHECK (origin IN ('llm','profile','user')),
  active INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE (decision_id, key)
);

-- Every weight move, so "why did I pick this" survives the next slider drag.
CREATE TABLE IF NOT EXISTS criteria_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  weights TEXT NOT NULL,                      -- JSON {criterion_key: weight}
  note TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS constraints (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  label TEXT NOT NULL,
  subject TEXT NOT NULL,                      -- attribute key | 'price' | 'availability'
  op TEXT NOT NULL
    CHECK (op IN ('max','min','equals','one_of','contains','is_true','is_false')),
  value_num REAL,
  value_text TEXT,                            -- JSON list for one_of
  unit TEXT,
  hard INTEGER NOT NULL DEFAULT 1,            -- 0 = a strong preference, folded in as a criterion
  active INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL
);

-- "Fine, 3 200 kr is close enough." Per candidate, per constraint, deliberate.
CREATE TABLE IF NOT EXISTS constraint_overrides (
  constraint_id INTEGER NOT NULL REFERENCES constraints(id) ON DELETE CASCADE,
  candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
  note TEXT,
  created_at TEXT NOT NULL,
  PRIMARY KEY (constraint_id, candidate_id)
);

-- ═══ facts ══════════════════════════════════════════════════════════════
-- Every (candidate, attribute) pair gets a row, always — including 'unknown'.
-- An absent row and a known-unknown are different things, and only one of them
-- is honest in a comparison table.
CREATE TABLE IF NOT EXISTS spec_values (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
  attribute_id INTEGER NOT NULL REFERENCES spec_attributes(id) ON DELETE CASCADE,
  status TEXT NOT NULL DEFAULT 'unknown'
    CHECK (status IN ('known','unknown','not_applicable','conflicting','unparsed','unverified')),
  value_num REAL,                             -- always in the canonical unit
  value_text TEXT,
  value_bool INTEGER,
  raw_text TEXT,                              -- verbatim from the page; the audit trail
  raw_unit TEXT,                              -- as printed, before conversion
  normalize_error TEXT,                       -- set when status='unparsed'
  certainty REAL NOT NULL DEFAULT 1.0 CHECK (certainty BETWEEN 0 AND 1),
  source_id INTEGER REFERENCES sources(id),
  extracted_by TEXT NOT NULL DEFAULT 'llm'
    CHECK (extracted_by IN ('llm','jsonld','manual')),
  prompt_version TEXT NOT NULL DEFAULT '',
  fetched_at TEXT,
  needs_backfill INTEGER NOT NULL DEFAULT 0,  -- sheet grew after this was enriched
  updated_at TEXT NOT NULL,
  UNIQUE (candidate_id, attribute_id)
);
CREATE INDEX IF NOT EXISTS idx_spec_values_backfill
  ON spec_values(candidate_id) WHERE needs_backfill = 1;

-- Losing values are kept, not discarded: a 'conflicting' cell must be able to
-- show both numbers with both sources rather than a silent pick.
CREATE TABLE IF NOT EXISTS spec_value_sources (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  spec_value_id INTEGER NOT NULL REFERENCES spec_values(id) ON DELETE CASCADE,
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  value_num REAL,
  value_text TEXT,
  value_bool INTEGER,
  raw_text TEXT,
  certainty REAL NOT NULL DEFAULT 1.0,
  won INTEGER NOT NULL DEFAULT 0,
  fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS judgements (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
  criterion_id INTEGER NOT NULL REFERENCES criteria(id) ON DELETE CASCADE,
  score REAL NOT NULL CHECK (score BETWEEN 0 AND 10),
  rationale TEXT NOT NULL DEFAULT '',
  citations TEXT NOT NULL DEFAULT '[]',       -- JSON list of source ids
  certainty REAL NOT NULL DEFAULT 0.7,
  prompt_version TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  UNIQUE (candidate_id, criterion_id)
);

-- ═══ price: what to poll, and what we saw ═══════════════════════════════
-- Two tables on purpose. A target is a stable URL re-checked on a schedule; an
-- observation is append-only history. Collapsing them loses one or the other.
CREATE TABLE IF NOT EXISTS offer_targets (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
  url TEXT NOT NULL,
  domain TEXT NOT NULL,
  retailer TEXT NOT NULL DEFAULT '',
  active INTEGER NOT NULL DEFAULT 1,
  added_by TEXT NOT NULL DEFAULT 'llm' CHECK (added_by IN ('llm','search','user')),
  last_checked_at TEXT,
  last_status TEXT,                           -- 'ok' | 'blocked' | 'gone' | 'error'
  consecutive_failures INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  UNIQUE (candidate_id, url)
);

CREATE TABLE IF NOT EXISTS price_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id INTEGER NOT NULL REFERENCES candidates(id) ON DELETE CASCADE,
  offer_target_id INTEGER REFERENCES offer_targets(id) ON DELETE SET NULL,
  source_id INTEGER REFERENCES sources(id),
  retailer TEXT NOT NULL DEFAULT '',
  domain TEXT NOT NULL DEFAULT '',
  -- min/max rather than a point price: prisjakt's AggregateOffer is a range,
  -- and a used or negotiated market (cars) has no point price at all. Equal
  -- min and max is the ordinary new-goods case.
  price_min REAL,
  price_max REAL,
  currency TEXT NOT NULL DEFAULT 'SEK',
  includes_vat INTEGER,                       -- NULL = unknown; B2B sites quote ex moms
  availability TEXT,                          -- InStock|OutOfStock|PreOrder|BackOrder|unknown
  shipping_note TEXT,
  method TEXT NOT NULL
    CHECK (method IN ('jsonld','microdata','og','llm_page','search_snippet','manual')),
  confidence REAL NOT NULL DEFAULT 0.5 CHECK (confidence BETWEEN 0 AND 1),
  observed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_price_history_candidate
  ON price_history(candidate_id, observed_at DESC);

-- The current price per (candidate, retailer). A view rather than a second
-- table, so "current" can never drift from the history it is derived from.
--
-- Ranked on (observed_at, id) rather than joined on MAX(observed_at): the
-- timestamp has second resolution, so two readings from one shop inside one
-- second both matched the max and the "current" price became two rows.
CREATE VIEW IF NOT EXISTS current_offers AS
SELECT * FROM (
  SELECT p.*, ROW_NUMBER() OVER (
           PARTITION BY p.candidate_id, p.domain
           ORDER BY p.observed_at DESC, p.id DESC
         ) AS rank_in_shop
  FROM price_history p
) WHERE rank_in_shop = 1;

-- ═══ the diff layer: the only way anything is written ═══════════════════
CREATE TABLE IF NOT EXISTS changesets (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  turn_id INTEGER REFERENCES turns(id) ON DELETE SET NULL,
  origin TEXT NOT NULL CHECK (origin IN ('assistant','user','scheduler')),
  state TEXT NOT NULL DEFAULT 'pending'
    CHECK (state IN ('pending','applied','partial','rejected','reverted')),
  summary TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  applied_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_changesets_pending
  ON changesets(decision_id, state, created_at);

CREATE TABLE IF NOT EXISTS changes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  changeset_id INTEGER NOT NULL REFERENCES changesets(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,
  kind TEXT NOT NULL,                         -- add_candidate|set_spec|set_weight|…
  target_type TEXT NOT NULL,
  target_key TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  -- Captured at apply time, not at propose time: the document may have moved
  -- in between, and a revert must restore what was actually replaced.
  before_json TEXT,
  rationale TEXT NOT NULL DEFAULT '',
  source_id INTEGER REFERENCES sources(id),
  certainty REAL NOT NULL DEFAULT 0,
  state TEXT NOT NULL DEFAULT 'pending'
    CHECK (state IN ('pending','applied','rejected','reverted'))
);
CREATE INDEX IF NOT EXISTS idx_changes_set ON changes(changeset_id, seq);

-- ═══ background work, caches, ledgers ═══════════════════════════════════
-- Interactive work is a turn. This is for price refresh, backfill and sweeps.
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  decision_id TEXT REFERENCES decisions(id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK (kind IN ('price_refresh','backfill','sweep')),
  status TEXT NOT NULL DEFAULT 'queued'
    CHECK (status IN ('queued','running','done','deferred','failed','cancelled')),
  -- 'deferred' is not a failure: the LLM tier was unreachable, or the credit
  -- cap was hit. The work waits, rather than the decision being marked broken.
  defer_reason TEXT,
  credits_spent INTEGER NOT NULL DEFAULT 0,
  fetches INTEGER NOT NULL DEFAULT 0,
  error TEXT,
  started_at TEXT,
  finished_at TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_decision ON runs(decision_id, created_at DESC);

CREATE TABLE IF NOT EXISTS run_steps (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  target_id TEXT NOT NULL DEFAULT '',
  -- Resume = skip any step already 'done' at the same input hash.
  input_hash TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued'
    CHECK (status IN ('queued','running','done','skipped','deferred','failed')),
  credits_spent INTEGER NOT NULL DEFAULT 0,
  error TEXT,
  started_at TEXT,
  finished_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_run_steps_idem
  ON run_steps(run_id, target_id, input_hash);

CREATE TABLE IF NOT EXISTS page_cache (
  url_hash TEXT PRIMARY KEY,                  -- sha256 of the requested URL
  url TEXT NOT NULL,
  final_url TEXT,
  role TEXT NOT NULL DEFAULT 'unknown',       -- drives the TTL: offer 6h, spec 30d
  http_status INTEGER,
  content_type TEXT,
  body TEXT,                                  -- raw HTML, byte-capped by net.py
  text TEXT,                                  -- extracted readable text
  jsonld TEXT,                                -- JSON list of every ld+json block
  etag TEXT,
  last_modified TEXT,
  bytes INTEGER NOT NULL DEFAULT 0,
  error TEXT,
  fetched_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_page_cache_fetched ON page_cache(fetched_at);

CREATE TABLE IF NOT EXISTS search_cache (
  query_hash TEXT PRIMARY KEY,                -- sha256(provider|query|params)
  provider TEXT NOT NULL,
  query TEXT NOT NULL,
  params TEXT NOT NULL DEFAULT '{}',
  results TEXT NOT NULL,                      -- JSON list of WebResult
  fetched_at TEXT NOT NULL
);

-- Every credit spent, so the monthly cap is a fact rather than an estimate.
CREATE TABLE IF NOT EXISTS search_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  provider TEXT NOT NULL,
  query TEXT NOT NULL,
  decision_id TEXT,
  turn_id INTEGER,
  credits INTEGER NOT NULL DEFAULT 1,         -- tavily basic=1, advanced=2
  results INTEGER NOT NULL DEFAULT 0,
  cached INTEGER NOT NULL DEFAULT 0,          -- served from cache; costs nothing
  month TEXT NOT NULL,                        -- 'YYYY-MM', the cap's grouping key
  error TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_search_calls_month ON search_calls(month, provider);

-- Per-domain politeness and circuit breaking. elgiganten.se answers 429 to a
-- plain fetch; retrying it on every run is how you get blocked properly.
CREATE TABLE IF NOT EXISTS domain_state (
  domain TEXT PRIMARY KEY,
  robots TEXT,                                -- raw robots.txt
  robots_fetched_at TEXT,
  last_request_at TEXT,
  consecutive_failures INTEGER NOT NULL DEFAULT 0,
  blocked_until TEXT,
  last_status INTEGER,
  note TEXT
);

CREATE TABLE IF NOT EXISTS metric_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,                         -- 'llm_call'|'search_call'|'fetch'|…
  decision_id TEXT,
  value REAL NOT NULL DEFAULT 1,
  meta TEXT,                                  -- JSON: model, tokens, cost, method
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_metric_events_kind ON metric_events(kind, created_at);

-- Explicit outcome marks only. Rejecting a candidate during curation is NOT a
-- brand dislike — it is usually "wrong price bracket". podcast-digest's
-- signals.py makes the same point about unstarred episodes: silence carries no
-- information, and treating it as dislike inverts the signal.
CREATE TABLE IF NOT EXISTS outcome_marks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  decision_id TEXT NOT NULL REFERENCES decisions(id) ON DELETE CASCADE,
  candidate_id INTEGER REFERENCES candidates(id) ON DELETE CASCADE,
  verdict TEXT NOT NULL CHECK (verdict IN
    ('bought','would_have_bought','ranked_too_low','ranked_too_high','regret')),
  note TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
-- keys: schema_version, profile_signal_cursor, last_price_refresh,
--       last_cache_sweep, profile_seeded
"""

SCHEMA_VERSION = 3


def _has_column(conn: sqlite3.Connection, table: str, column: str) -> bool:
    # PRAGMA table_info is the only way to ask: SQLite has no
    # `ADD COLUMN IF NOT EXISTS`, and a duplicate ADD is a hard error.
    return any(row["name"] == column for row in conn.execute(f"PRAGMA table_info({table})"))


def _migrate_2_source_note(conn: sqlite3.Connection) -> None:
    """`sources.note` — why a fetch was refused (see SCHEMA).

    Guarded by a column check because SQLite has no `ADD COLUMN IF NOT EXISTS`
    and a duplicate ADD is a hard error, so a half-applied upgrade re-run would
    otherwise leave a database that can never be opened again.
    """
    if not _has_column(conn, "sources", "note"):
        conn.execute("ALTER TABLE sources ADD COLUMN note TEXT NOT NULL DEFAULT ''")


#: Forward-only migrations, keyed by the version each one PRODUCES. `SCHEMA`
#: always creates a fresh database at `SCHEMA_VERSION`, so a new deployment runs
#: none of these; an existing one runs every step above its stored version. Each
#: step must be idempotent, because a crash between the step and the version
#: stamp would otherwise leave a database that can never be opened again. A
#: plain SQL string suffices when every statement is `... IF NOT EXISTS`;
#: anything that is not — `ALTER TABLE ADD COLUMN`, which SQLite rejects on a
#: second run — is a callable that checks first.
def _migrate_3_current_offers(conn: sqlite3.Connection) -> None:
    """Rebuild `current_offers` with a deterministic tie-break (see SCHEMA).

    `CREATE VIEW IF NOT EXISTS` in the schema string cannot replace an existing
    view, so the old definition would survive forever on a database created
    before this. Dropping first is safe: a view holds no data.
    """
    conn.execute("DROP VIEW IF EXISTS current_offers")
    conn.executescript(
        """
        CREATE VIEW IF NOT EXISTS current_offers AS
        SELECT * FROM (
          SELECT p.*, ROW_NUMBER() OVER (
                   PARTITION BY p.candidate_id, p.domain
                   ORDER BY p.observed_at DESC, p.id DESC
                 ) AS rank_in_shop
          FROM price_history p
        ) WHERE rank_in_shop = 1;
        """
    )


_MIGRATIONS: dict[int, str | Callable[[sqlite3.Connection], None]] = {
    2: _migrate_2_source_note,
    3: _migrate_3_current_offers,
}


def _apply_migrations(conn: sqlite3.Connection) -> None:
    row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    current = int(row["value"]) if row is not None else 0
    for version in range(current + 1, SCHEMA_VERSION + 1):
        step = _MIGRATIONS.get(version)
        if callable(step):
            step(conn)
        elif step:
            conn.executescript(step)
        conn.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(version),))
    conn.commit()


def connect(path: Path) -> sqlite3.Connection:
    """Open (creating if needed) the database at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: uvicorn runs one event loop on one thread, so
    # this connection is never touched concurrently in production, but ASGI test
    # transports run the app in a worker thread different from the one that
    # called connect() — sqlite3's thread-affinity check rejects that on the
    # first query. sqlite3's own global lock still serialises access, so WAL's
    # reader/writer concurrency below is not weakened by it.
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    # The API and the scheduler's jobs hit this file from the same process but
    # different tasks; WAL lets a reader proceed without waiting on a writer.
    conn.execute("PRAGMA journal_mode = WAL")
    # A price refresh and an interactive apply can collide. Wait rather than
    # raise: 30 s is far longer than any write here takes.
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.executescript(SCHEMA)
    conn.execute(
        "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )
    conn.commit()
    _apply_migrations(conn)
    return conn
