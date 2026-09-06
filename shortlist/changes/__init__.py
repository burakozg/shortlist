"""The diff layer: the only way anything reaches the document.

Nothing writes to the document tables directly. A caller — the assistant, the
page, the scheduler — builds a *changeset*, and a separate, explicit act applies
it. For the assistant that separation is a security property rather than a
convention: its tools have no writer to call, so a retailer page that tries to
talk it into changing your budget produces, at worst, a proposal you decline.

For your own edits the separation buys something different: one timeline that
explains every value in the document, and an undo that works because the prior
state was captured at the moment it was replaced rather than reconstructed
afterwards.
"""

from __future__ import annotations

from .service import (
    ChangeDraft,
    apply_changeset,
    list_changesets,
    open_changesets,
    propose,
    reject_changeset,
    revert_changeset,
    timeline,
    user_edit,
)

__all__ = [
    "ChangeDraft",
    "apply_changeset",
    "list_changesets",
    "open_changesets",
    "propose",
    "reject_changeset",
    "revert_changeset",
    "timeline",
    "user_edit",
]
