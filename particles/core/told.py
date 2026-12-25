# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""What a session was told, and whether a claim adds nothing to it.

A claim extracted from a session transcript may only repeat context that was
put in front of the session: a line of a rule file the harness loaded, a belief
the store showed it, the harness's own environment block, or a notice the
harness wrote into a user turn. This module is the pure half of that question:

* :class:`TellerClass`, the four kinds of teller the Engine branches on, and
  :data:`PRECEDENCE`, the order a sentence told by several is attributed in;
* :class:`ToldSentence` and :class:`ToldInput`, the plain values the ``TOLD``
  ladder reads (:func:`particles.core.ladders.told_ladder`);
* the matching rules its three rungs apply: :func:`told_exact`,
  :func:`told_contained` (with the identifier guard and negators kept as
  content) and :func:`environment_locative`;
* :func:`split_sentences` and :func:`harness_notices`, which turn told text
  into the sentences a candidate is matched against;
* the four particle property keys a told claim carries (§1).

A match says only that the claim *adds nothing to* the told sentence. It never
says the session had no other support for it, so no verdict here withholds a
claim (§ Trade-offs).

Pure: no I/O, no logging.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

from particles.core.duplicate_key import normalize_content

__all__ = [
    "BASIS_KEY",
    "BASIS_TOLD",
    "CONTAINMENT_DEFAULT",
    "LOCATIVES",
    "NEGATORS",
    "PRECEDENCE",
    "TOLD_BY_KEY",
    "TOLD_CLASS_KEY",
    "TOLD_PROPERTY_KEYS",
    "TOLD_RULE_KEY",
    "TellerClass",
    "ToldInput",
    "ToldSentence",
    "content_tokens",
    "environment_locative",
    "harness_notices",
    "identifiers",
    "is_told",
    "split_sentences",
    "told_contained",
    "told_exact",
    "told_properties",
]

#: ``told`` on a claim that adds nothing to a told passage; absent means observed.
BASIS_KEY = "extraction:basis"
#: The one value :data:`BASIS_KEY` takes.
BASIS_TOLD = "told"
#: The teller's source key: a corpus entry id, or ``harness:<label>``.
TOLD_BY_KEY = "extraction:told_by"
#: The teller class (:class:`TellerClass`), so a reader names the teller rightly.
TOLD_CLASS_KEY = "extraction:told_class"
#: The deciding rung's stamp, ``name@version``.
TOLD_RULE_KEY = "extraction:told_rule"
#: Every key a told verdict writes; removed together to undo one.
TOLD_PROPERTY_KEYS: tuple[str, ...] = (BASIS_KEY, TOLD_BY_KEY, TOLD_CLASS_KEY, TOLD_RULE_KEY)

#: The compiled-in containment floor of ``told-contained`` (owner ruling).
CONTAINMENT_DEFAULT = 0.8


class TellerClass(StrEnum):
    """Who put a passage in front of the session.

    The Engine branches on the class only; a harness's own kind of record
    travels beside it as an opaque label.
    """

    STORE = "store"
    """A belief the store showed: an exposure or a served result."""
    DOCUMENT = "document"
    """An authored file the harness loaded: a rule file, a memory file."""
    ENVIRONMENT = "environment"
    """The harness's environment block: the working directory and its kin."""
    HARNESS = "harness"
    """A notice the harness wrote into a user turn."""


#: The order a sentence told by several tellers is attributed in, nearest the
#: origin first: a projected ``MEMORY.md`` line is the store's output before it
#: is a document's line, and a notice that quotes a rule file relays the file.
PRECEDENCE: tuple[TellerClass, ...] = (
    TellerClass.STORE,
    TellerClass.DOCUMENT,
    TellerClass.ENVIRONMENT,
    TellerClass.HARNESS,
)


@dataclass(frozen=True)
class ToldSentence:
    """One sentence of told context, and who told it."""

    text: str
    teller_class: TellerClass
    told_by: str
    """The teller's source key: the shown belief's own source key,
    the document's corpus entry id, or ``harness:<label>``."""
    label: str = ""
    """The harness's own kind for the passage, recorded and never branched on."""


class ToldInput(NamedTuple):
    """What the ``TOLD`` ladder reads about one (candidate, told sentence) pair."""

    candidate: str
    sentence: ToldSentence
    environment_paths: tuple[str, ...] = ()
    """The paths the session's environment item named (``told-environment``)."""
    containment: float = CONTAINMENT_DEFAULT
    """The floor of ``told-contained``, from ``extraction.told.containment``."""


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

#: Words a restatement may drop or add without saying anything else. Never a
#: negator: "commits do not need -s" must not be contained in "commits need -s".
_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "from",
        "with",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "which",
        "who",
        "whom",
        "whose",
        "what",
        "when",
        "where",
        "how",
        "per",
        "via",
        "into",
        "onto",
        "than",
        "then",
        "so",
        "such",
        "also",
        "just",
        "only",
        "very",
        "can",
        "could",
        "should",
        "would",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "i",
        "we",
        "you",
        "he",
        "she",
        "they",
        "them",
        "our",
        "your",
        "their",
        "my",
        "me",
        "us",
    ]
)

#: Kept as content tokens whatever the stop list says.
NEGATORS = frozenset({"not", "no", "never", "without", "n't", "nor", "none", "cannot"})

_BACKTICK = re.compile(r"`([^`]+)`")
_WORD = re.compile(r"[\w'./:@~+-]+", re.UNICODE)
_EDGE = ".,;:!?\"'()[]{}<>"


def _clean(token: str) -> str:
    return token.strip(_EDGE)


def _words(text: str) -> list[str]:
    out: list[str] = []
    for raw in _WORD.findall(text.replace("`", " ")):
        token = _clean(raw).lower()
        token = token.rstrip("/") or token  # a directory with or without its slash
        if not token:
            continue
        if token.endswith("n't") and token != "n't":
            # "don't" says "do" and "not"; the negator must survive.
            out.extend((token[:-3], "n't"))
            continue
        out.append(token)
    return out


def content_tokens(text: str) -> frozenset[str]:
    """The words of ``text`` that carry content: stop words out, negators in."""
    return frozenset(w for w in _words(text) if w and (w in NEGATORS or w not in _STOP_WORDS))


def _is_identifier(token: str) -> bool:
    return "/" in token or "://" in token or any(c.isdigit() for c in token)


def identifiers(text: str) -> frozenset[str]:
    """The identifier-bearing tokens of ``text``: paths, URLs, tokens with a digit,
    backticked spans. Compared as written, trailing punctuation trimmed."""
    found = {_clean(span) for span in _BACKTICK.findall(text)}
    for raw in _WORD.findall(_BACKTICK.sub(" ", text)):
        token = _clean(raw)
        if token and _is_identifier(token):
            found.add(token)
    return frozenset(t.rstrip("/") or t for t in found if t)


# ---------------------------------------------------------------------------
# The three rungs' rules
# ---------------------------------------------------------------------------


def told_exact(candidate: str, sentence: str) -> bool:
    """The candidate is the sentence under the normaliser."""
    return bool(sentence.strip()) and normalize_content(candidate) == normalize_content(sentence)


def told_contained(candidate: str, sentence: str, floor: float = CONTAINMENT_DEFAULT) -> bool:
    """At least ``floor`` of the candidate's content tokens are in the sentence,
    the two carry the same negators, and every identifier the candidate names
    is in the sentence too."""
    tokens = content_tokens(candidate)
    if not tokens:
        return False
    told = content_tokens(sentence)
    if len(tokens & told) < floor * len(tokens):
        return False
    # Polarity guard: a short claim can lose its one negator and still meet
    # the floor, so the two must carry the same negators.
    if tokens & NEGATORS != told & NEGATORS:
        return False
    # Whole identifiers only: a substring test would pass 8100 against 81000.
    return identifiers(candidate) <= identifiers(sentence)


#: The phrases ``told-environment`` reads as stating a location.
LOCATIVES: tuple[str, ...] = (
    "is at",
    "is located at",
    "lives in",
    "is checked out at",
    "the working directory is",
)


def environment_locative(candidate: str, paths: Iterable[str]) -> bool:
    """The candidate names one of ``paths``, no other identifier, and states a location."""
    named = {p.rstrip("/") for p in paths if p}
    found = identifiers(candidate)
    if not found or not all(i.rstrip("/") in named for i in found):
        return False
    lowered = " ".join(candidate.lower().split())
    return any(phrase in lowered for phrase in LOCATIVES)


# ---------------------------------------------------------------------------
# Told text into sentences
# ---------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\"'(\[])")
_LIST_MARK = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_HEADING_MARK = re.compile(r"^\s*#{1,6}\s+")


def split_sentences(text: str) -> list[str]:
    """The sentences of a told passage, in order, list and heading marks removed.

    A line is a unit (a rule file's bullet is one rule); a line holding several
    sentences is split at each sentence end. Blank results are dropped.
    """
    out: list[str] = []
    for line in text.splitlines():
        line = _HEADING_MARK.sub("", _LIST_MARK.sub("", line)).strip()
        if not line:
            continue
        out.extend(s.strip() for s in _SENTENCE_END.split(line) if s.strip())
    return out


#: A turn heading of a distilled session transcript (``## User``, optionally
#: with a day mark), as :mod:`particles.extraction.day_marks` defines it.
#: ASCII digits only, as there: the escape that keeps a turn's own words from
#: opening a turn covers exactly the headings this reads (security review RC13).
_TURN_HEADING = re.compile(r"^## (User|Assistant)(?: · [0-9]{4}-[0-9]{2}-[0-9]{2})?$", re.M)
_NOTICE = re.compile(r"<system-reminder>(.*?)</system-reminder>", re.S)


def harness_notices(transcript: str) -> list[str]:
    """The harness notices inside the user turns of a distilled transcript.

    A notice is a ``<system-reminder>`` block the harness wrote into a user
    turn's text; it is the harness speaking, not the person.
    """
    notices: list[str] = []
    headings = list(_TURN_HEADING.finditer(transcript))
    for n, heading in enumerate(headings):
        if heading.group(1) != "User":
            continue
        end = headings[n + 1].start() if n + 1 < len(headings) else len(transcript)
        body = transcript[heading.end() : end]
        notices.extend(m.group(1).strip() for m in _NOTICE.finditer(body) if m.group(1).strip())
    return notices


# ---------------------------------------------------------------------------
# The basis on a particle
# ---------------------------------------------------------------------------


def told_properties(sentence: ToldSentence, rule: str) -> dict[str, str]:
    """The four properties an admitted ``TOLD`` verdict writes."""
    return {
        BASIS_KEY: BASIS_TOLD,
        TOLD_BY_KEY: sentence.told_by,
        TOLD_CLASS_KEY: sentence.teller_class.value,
        TOLD_RULE_KEY: rule,
    }


def is_told(properties: Mapping[str, object] | None) -> bool:
    """Whether a particle's properties mark it told."""
    return bool(properties) and (properties or {}).get(BASIS_KEY) == BASIS_TOLD
