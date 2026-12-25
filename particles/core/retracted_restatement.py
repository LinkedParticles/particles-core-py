# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The pure decisions of the retracted-restatement finder.

An ACTIVE belief whose embedding is near a belief the operator retracted
(``EXPLICIT_RETRACTION``) may restate it. The cosine gate in front of this
module is a candidate gate, not a rung. For each pair the gate
passes, the duplicate ladder's pure and local rungs run:
``duplicate_key`` answers ``SAME`` on a verbatim copy, and
``identifier_cross`` answers ``DIFFERENT`` when each claim names a
digit-bearing identifier the other lacks, which withholds the
pair. When both abstain the finder reports the pair, since the finding is
advisory and the operator decides.

A belief whose text names a particle id is about the store's records, not a
claim about the world, and is left out of the candidates. That
reads one claim, so it is a candidate rule, not a rung.

The gather (the vectors, the anchors, the retraction events) and the wording
are ``operations/lint/retracted_restatement.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from particles.core.ladders import IDENTIFIER_CROSS, RESTATEMENT_KEY
from particles.core.record_id import DISPLAY_ID, UUID
from particles.core.rung_ladder import DuplicateVerdict

#: A particle's display id (``p-`` and eight hex digits), a full UUID, or the
#: word "particle" followed by an eight-hex-digit id prefix: the forms a claim
#: about a record names its record by.
_RECORD_ID = re.compile(
    rf"(?<![0-9a-z]){DISPLAY_ID}(?![0-9a-z])"
    rf"|(?<![0-9a-z]){UUID}(?![0-9a-z])"
    r"|\bparticles?\s+[`'\"]?[0-9a-f]{8}(?![0-9a-z])",
    re.IGNORECASE,
)


def names_a_record(text: str) -> bool:
    """Whether ``text`` names a particle by its id, so it is about a record."""
    return _RECORD_ID.search(text) is not None


class PairOutcome(StrEnum):
    """What the finder does with one pair the cosine gate passed."""

    REPORT = "report"
    WITHHELD_IDENTIFIER_CROSS = "identifier_cross"


@dataclass(frozen=True, slots=True)
class PairDecision:
    """One pair's outcome, and the rung that decided it (``None`` when none did)."""

    outcome: PairOutcome
    decided_by: str | None = None


def decide_pair(active_text: str, retracted_text: str) -> PairDecision:
    """Run the duplicate ladder's pure and local rungs on one gated pair.

    ``duplicate_key`` first: a verbatim copy under the §6.10 key is reported,
    stamped with the rung. Then ``identifier_cross``: crossed identifiers
    withhold the pair. When both abstain the pair is reported with no rung,
    since the similarity gate is not a rung.
    """
    pair = (active_text, retracted_text)
    if RESTATEMENT_KEY.decide is not None and RESTATEMENT_KEY.decide(pair) is DuplicateVerdict.SAME:
        return PairDecision(PairOutcome.REPORT, decided_by=str(RESTATEMENT_KEY.stamp))
    if (
        IDENTIFIER_CROSS.decide is not None
        and IDENTIFIER_CROSS.decide(pair) is DuplicateVerdict.DIFFERENT
    ):
        return PairDecision(
            PairOutcome.WITHHELD_IDENTIFIER_CROSS, decided_by=str(IDENTIFIER_CROSS.stamp)
        )
    return PairDecision(PairOutcome.REPORT)
