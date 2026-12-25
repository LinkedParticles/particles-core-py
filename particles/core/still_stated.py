# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Whether a source's text still states a claim.

When a ``MUTABLE`` source is extracted again, the new reading may leave out a
fact the document still states. This module is the pure half of the question
the generation cascade asks before it retires such a claim:

* :func:`anchors`, the literal strings a claim cannot be stated without (code
  spans, a capitalised word joined to a number, digit-bearing tokens), and
  :func:`enough_anchors`, whether they are distinctive enough to look for;
* :func:`read_statement`, the rule of ``still_stated@1``: every anchor in the
  text, all of them inside one window around the rarest, and most of the
  claim's words in that window;
* :class:`StatedInput`, the plain value the ``STATED`` ladder reads
  (:func:`particles.core.ladders.still_stated_ladder`);
* the ``still_stated`` annotation an admitted verdict leaves on the claim.

The rule can find a claim stated; it cannot find one dropped. A missing anchor
says only that these words are gone, and the text may say the same thing in
others, so every miss is an abstention and the cascade does what it did
before. The window, the share and the anchor rule are part of the rung's
version: changing one is a new version with its own labels.

Pure: no I/O, no logging.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

__all__ = [
    "MIN_LONE_ANCHOR",
    "STILL_STATED_KEY",
    "MAX_WINDOWS",
    "WINDOW",
    "WORD_SHARE",
    "StatedAbstain",
    "StatedInput",
    "StatedMatch",
    "StatedReading",
    "anchors",
    "carried_before",
    "enough_anchors",
    "read_statement",
    "still_stated_annotation",
]

#: Characters either side of the rarest anchor that must hold the other anchors.
WINDOW = 800
#: The share of the claim's words the window must hold.
WORD_SHARE = 0.6
MAX_WINDOWS = 64
"""How many occurrences of the rarest anchor are read, first in the text first.

A bound on the work one claim costs under the writer lock, whatever a source
repeats. A statement past it is not found, which is an abstention.
"""
#: The shortest anchor that is enough on its own.
MIN_LONE_ANCHOR = 8

#: The ``properties`` key an admitted verdict's annotation sits under.
STILL_STATED_KEY = "still_stated"

_CODE_SPAN = re.compile(r"`([^`]{3,})`")
# A capitalised word joined to a number: a record id, a standard, a version.
_NAMED_NUMBER = re.compile(r"\b[A-Z][A-Za-z]+[- ]\d[\w.-]*\b")
_FIGURE = re.compile(r"\b[\w.,/-]*\d[\w.,/-]*\b")
_WORD = re.compile(r"[a-z][a-z_-]{3,}")
_PLAIN_WORD = re.compile(r"[A-Za-z]+")


class StatedAbstain(StrEnum):
    """Why the rule did not find a claim stated."""

    NO_ANCHOR = "no_anchor"
    """The claim names nothing literal enough to look for."""
    NOT_FOUND = "not_found"
    """An anchor is gone, the anchors are apart, or too few of the words are near."""


class StatedInput(NamedTuple):
    """One claim and the source text it is looked for in."""

    claim: str
    text: str


@dataclass(frozen=True)
class StatedMatch:
    """Where the text states the claim."""

    start: int
    """The start of the window that held every anchor."""
    end: int
    """The end of that window."""
    share: float
    """The share of the claim's words the window holds."""


@dataclass(frozen=True)
class StatedReading:
    """The rule's reading of one claim: a match, or the reason there is none."""

    match: StatedMatch | None
    abstain: StatedAbstain | None

    @property
    def stated(self) -> bool:
        return self.match is not None


def anchors(claim: str) -> tuple[str, ...]:
    """The literal strings ``claim`` cannot be stated without, longest first.

    Each backtick code span of three or more characters; each capitalised word
    joined by a space or hyphen to a token that starts with a digit; and each
    token outside a code span, two or more characters long, that holds a
    digit.
    """
    found = {m.strip() for m in _CODE_SPAN.findall(claim)}
    found.update(_NAMED_NUMBER.findall(claim))
    bare = _CODE_SPAN.sub(" ", claim)
    found.update(f.strip(".,") for f in _FIGURE.findall(bare) if len(f.strip(".,")) >= 2)
    found.discard("")
    return tuple(sorted(found, key=lambda a: (-len(a), a)))


def enough_anchors(found: tuple[str, ...]) -> bool:
    """Whether ``found`` is distinctive enough to look for.

    Two anchors, or one of :data:`MIN_LONE_ANCHOR` or more characters that is
    not a single letters-only word: an ordinary word in a code span matches
    wherever the word is used.
    """
    if len(found) >= 2:
        return True
    if len(found) != 1:
        return False
    return len(found[0]) >= MIN_LONE_ANCHOR and not _PLAIN_WORD.fullmatch(found[0])


def read_statement(claim: str, text: str) -> StatedReading:
    """Whether ``text`` states ``claim``, by the rule of ``still_stated@1``.

    Every anchor is in the text; some window of :data:`WINDOW` characters
    either side of an occurrence of the rarest anchor holds all of them; and
    that window holds at least :data:`WORD_SHARE` of the claim's distinct
    lower-case words of four or more letters. Of several such windows the one
    holding most of the claim is returned. Only the first
    :data:`MAX_WINDOWS` occurrences of the rarest anchor are read.
    """
    found = anchors(claim)
    if not enough_anchors(found):
        return StatedReading(None, StatedAbstain.NO_ANCHOR)
    if any(a not in text for a in found):
        return StatedReading(None, StatedAbstain.NOT_FOUND)
    words = set(_WORD.findall(claim.lower()))
    rarest = min(found, key=lambda a: (text.count(a), -len(a), a))
    best: StatedMatch | None = None
    at = text.find(rarest)
    for _ in range(MAX_WINDOWS):
        if at == -1:
            break
        lo, hi = max(0, at - WINDOW), min(len(text), at + len(rarest) + WINDOW)
        window = text[lo:hi]
        if all(a in window for a in found):
            lowered = window.lower()
            share = sum(w in lowered for w in words) / len(words) if words else 1.0
            if share >= WORD_SHARE and (best is None or share > best.share):
                best = StatedMatch(lo, hi, share)
        at = text.find(rarest, at + 1)
    if best is None:
        return StatedReading(None, StatedAbstain.NOT_FOUND)
    return StatedReading(best, None)


def still_stated_annotation(snapshot_id: str, decided_by: str) -> Mapping[str, str]:
    """The annotation a carry leaves: the snapshot that states the claim, and the rung."""
    return {"snapshot_id": snapshot_id, "decided_by": decided_by}


def carried_before(properties: Mapping[str, object] | None, newest_snapshot_id: str | None) -> bool:
    """Whether the newest snapshot a claim's refs name is one this question kept it for.

    Asking such a claim again is a re-ask: no reading has produced it since
    the rule last kept it. A claim kept once and then stated again by an
    ordinary reading (its refs name a newer snapshot than the annotation's)
    is a first ask.
    """
    annotation = (properties or {}).get(STILL_STATED_KEY)
    if not isinstance(annotation, Mapping) or newest_snapshot_id is None:
        return False
    return annotation.get("snapshot_id") == newest_snapshot_id
