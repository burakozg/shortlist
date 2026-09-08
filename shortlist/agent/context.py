"""Assembling what the model sees each turn.

Two halves, and the first is the important one.

**The document is serialized fresh on every turn.** Not summarised, not
remembered from last time — read out of the database and rendered. That is how
the assistant sees edits the person made by hand between turns, and it is why
the conversation and the table cannot drift apart. It also means the model never
has to be told what it changed, because it did not change anything.

**History is verbatim while it is short and summarised once it is long.** The
summary is stored rather than recomputed, so the same past does not get
re-narrated differently on every turn — a thread whose history keeps subtly
changing is one where the model contradicts itself for no visible reason.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from .. import store
from ..config import Settings
from ..decide import staleness
from ..llm import prompts
from ..utils import iso_now, today

#: Rough characters per token. Only used to decide when to summarise, so being
#: off by 20 % costs an early or late fold, not correctness.
CHARS_PER_TOKEN = 4


def serialise_document(conn: sqlite3.Connection, did: str, scorecard: dict[str, Any]) -> str:
    """The whole shortlist as markdown, compact enough to send every turn."""
    decision = store.get_decision(conn, did)
    if decision is None:  # pragma: no cover — callers check first
        return "(no such decision)"
    attributes = store.list_attributes(conn, did)
    candidates = {int(c["id"]): c for c in store.list_candidates(conn, did)}
    criteria = store.list_criteria(conn, did)
    constraints = store.list_constraints(conn, did)

    out = [
        f"# {decision['title']}  (document version {decision['document_version']})",
        "",
        f"**What they asked for:** {decision['brief_text']}" if decision["brief_text"] else "",
        "",
        "## What matters, and how much",
    ]
    if criteria:
        for criterion in criteria:
            direction = {"higher_better": "more is better", "lower_better": "less is better"}.get(
                str(criterion["direction"]), str(criterion["direction"])
            )
            out.append(f"- {criterion['label']}: weight {criterion['weight']}/10 ({direction})")
    else:
        out.append("- nothing weighted yet")

    if constraints:
        out += ["", "## Hard limits"]
        value = ""
        for constraint in constraints:
            value = str(
                constraint["value_num"]
                if constraint["value_num"] is not None
                else constraint["value_text"] or ""
            )
            hard = "must" if constraint["hard"] else "prefers"
            out.append(
                f"- {constraint['label']} ({hard}: {constraint['subject']} "
                f"{constraint['op']} {value})"
            )

    out += ["", "## The shortlist"]
    if not candidates:
        out.append("(no candidates yet)")

    for entry in list(scorecard["ranked"]) + list(scorecard["excluded"]):
        candidate = candidates.get(entry["candidate_id"])
        if candidate is None:
            continue
        name = f"{candidate['brand']} {candidate['model']} {candidate['variant']}".strip()
        score = "no score yet" if entry["score"] is None else f"score {entry['score']:.2f}"
        coverage = f"{entry['coverage']:.0%} of your criteria known"
        # The id is not decoration: `research_candidate`, `find_offers` and
        # `propose_candidate_status` all require one, and without it here the
        # model has to guess. It guessed 1, 2, 3 and every call failed.
        header = f"### {name} (candidate {entry['candidate_id']}) — {score}, {coverage}"
        if entry["excluded"]:
            failed = [c["label"] for c in entry["constraints"] if c["outcome"] == "fail"]
            header += f"  [EXCLUDED: fails {', '.join(failed)}]"
        out.append(header)
        if candidate["rationale"]:
            out.append(f"_{candidate['rationale']}_")

        for attribute in attributes:
            cell = entry["cells"].get(attribute["key"])
            if cell is None:
                continue
            line = f"- {attribute['label']} ({attribute['key']}): {cell['display']}"
            marks = []
            if cell["status"] == "unknown":
                marks.append("NOT KNOWN")
            elif cell["status"] == "unverified":
                marks.append("UNVERIFIED — the quoted text was not found on the page")
            elif cell["status"] == "unparsed":
                marks.append("kept as text, not comparable")
            if cell["stale"]:
                marks.append("STALE")
            if cell["age"]:
                marks.append(cell["age"])
            if not cell["scored"]:
                marks.append("not weighted")
            if marks:
                line += f"  [{'; '.join(marks)}]"
            out.append(line)
        unknown_constraints = [
            c["label"] for c in entry["constraints"] if c["outcome"] == "unknown"
        ]
        if unknown_constraints:
            out.append(f"- may not meet: {', '.join(unknown_constraints)}")
        out.append("")

    if scorecard.get("too_close"):
        out.append("**The top two are inside the tie band — this is too close to call.**")

    pending = store.count_pending_changes(conn, did)
    if pending:
        out.append(f"\n_There are already {pending} proposed changes waiting for them to review._")
    return "\n".join(line for line in out if line is not None)


def build_messages(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    did: str,
    thread_id: int,
    scorecard: dict[str, Any],
    message: str,
) -> list[dict[str, Any]]:
    """System prompt, profile, document, history, then what they just said."""
    now = today()
    system, user, _version = prompts.render("system", 1, message=message, today=now, year=now[:4])
    profile = prompts.format_profile(store.list_profile_prefs(conn))

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {
            "role": "system",
            "content": (
                "What this person cares about, across every purchase:\n\n"
                f"{profile}\n\n"
                "The shortlist as it stands right now — including anything they "
                "have edited by hand:\n\n"
                f"{serialise_document(conn, did, scorecard)}"
            ),
        },
    ]

    summary = conn.execute(
        "SELECT * FROM thread_summaries WHERE thread_id = ? "
        "ORDER BY covers_through_turn_id DESC LIMIT 1",
        (thread_id,),
    ).fetchone()
    covered = int(summary["covers_through_turn_id"]) if summary else 0
    if summary:
        messages.append(
            {
                "role": "system",
                "content": f"Earlier in this conversation:\n\n{summary['summary']}",
            }
        )

    for row in conn.execute(
        "SELECT role, content FROM turns WHERE thread_id = ? AND id > ? AND role != 'tool' "
        "ORDER BY id",
        (thread_id, covered),
    ):
        if row["content"]:
            messages.append({"role": row["role"], "content": row["content"]})

    messages.append({"role": "user", "content": user})
    return messages


def should_summarise(messages: list[dict[str, Any]], settings: Settings) -> bool:
    total = sum(len(str(m.get("content") or "")) for m in messages)
    return total / CHARS_PER_TOKEN > settings.agent.summarize_above_tokens


def store_summary(
    conn: sqlite3.Connection, thread_id: int, through_turn_id: int, summary: str
) -> None:
    conn.execute(
        "INSERT INTO thread_summaries (thread_id, covers_through_turn_id, summary, created_at) "
        "VALUES (?,?,?,?)",
        (thread_id, through_turn_id, summary, iso_now()),
    )


def thread_id_for(conn: sqlite3.Connection, did: str) -> int:
    """The decision's thread, created if a decision predates threads."""
    row = conn.execute("SELECT id FROM threads WHERE decision_id = ?", (did,)).fetchone()
    if row is not None:
        return int(row["id"])
    cursor = conn.execute(
        "INSERT INTO threads (decision_id, created_at) VALUES (?,?)", (did, iso_now())
    )
    return int(cursor.lastrowid or 0)


def humanise_age(iso: str | None) -> str:
    return staleness.humanize(iso)
