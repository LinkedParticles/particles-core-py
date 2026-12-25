# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""What counts as one source in the co-evidential merge.

The merge discounts members of one ``CO_EVIDENTIAL`` group that share a source
key by ``1/k`` (:func:`~particles.core.scoring.confidence.merge_co_evidential_confidence`).
A claim a session was only told is keyed by its teller, so a session's echo of
a rule file and the rule file's own claim count once, not twice. Every caller
that computes the key calls this one function.
"""

from __future__ import annotations

from particles.core.open_enum import is_unrecognised
from particles.core.schema import Particle, ProvenanceRefType
from particles.core.scoring.confidence import CalibrationSource, merge_co_evidential_parts
from particles.core.told import TOLD_BY_KEY

__all__ = ["co_evidential_source_key", "merge_group_confidence"]


def co_evidential_source_key(particle: Particle) -> str:
    """The told claim's teller, else its first SOURCE ref's corpus entry, else its id."""
    told_by = (particle.properties or {}).get(TOLD_BY_KEY)
    if isinstance(told_by, str) and told_by:
        return told_by
    for ref in particle.provenance:
        if ref.type == ProvenanceRefType.SOURCE and ref.corpus_entry_id:
            return ref.corpus_entry_id
    return particle.id


def merge_group_confidence(parts: list[list[tuple[Particle, float, str]]]) -> float:
    """The confidence a co-evidential group shows, one voice per agent principal.

    Each member is ``(belief, its effective confidence, its source key)``. An
    agent chooses the excerpt behind each belief it asserts and may link its own
    beliefs, so several of them are one witness however many entries they cite:
    within a part, only the principal's highest one is merged. A group from one
    agent therefore never shows more than its highest member (security review
    2026-12-23-1, RD10). Every reader that merges a group calls this function.
    """
    return merge_co_evidential_parts([_one_voice_per_agent(part) for part in parts])


def _one_voice_per_agent(part: list[tuple[Particle, float, str]]) -> list[tuple[float, str]]:
    entries: list[tuple[float, str]] = []
    highest: dict[str, tuple[float, str]] = {}
    for belief, confidence, source_key in part:
        entry = (confidence, source_key)
        source = belief.confidence.calibration_source
        # A source this SDK cannot read earns no corroboration either.
        if source is not CalibrationSource.AGENT_ASSERTED and not is_unrecognised(source):
            entries.append(entry)
            continue
        held = highest.get(belief.asserted_by)
        if held is None or (-entry[0], entry[1]) < (-held[0], held[1]):
            highest[belief.asserted_by] = entry
    return entries + list(highest.values())
