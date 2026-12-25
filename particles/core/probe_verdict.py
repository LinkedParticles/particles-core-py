# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The probe-verdict key: what a remembered pairwise probe answer is keyed on.

A pairwise LLM probe asks one question about two claims. Its answer is a
record (D1): a fact about two contents at one prompt version, not a
property of either particle and not a relation between them. This module is
the pure half of that record, shared by the store that keeps it and the
operations that consult it:

* :class:`ProbeKind` names which question was asked. Each kind has its own
  prompt and is keyed separately.
* :func:`prompt_hash` turns the text of a prompt, rendered with placeholders,
  into the version string a record is keyed on. Each probe exposes its own
  hash from the one function that builds its prompt, so the key cannot drift
  from the text.
* :func:`verdict_key` turns two claim contents into the ordered pair of
  content hashes. Symmetric questions sort the pair; the update-slot question
  is directional (earlier, later) and keeps the order it was asked in.
* :func:`remembered_clear` decides whether a pair's recorded answers already
  clear it, so no new call is needed.
* :func:`subject_link_key` keys the one kind that is not a pair of claims: the
  subject-link judge's pick among a name's Wikidata candidates.
* :func:`rung_kind` names the record set of a deterministic ladder rung,
  whose verdicts the ledger keeps beside the probes'.
* :func:`owner_kind`, :class:`LabelSet`, :func:`owner_key`,
  :func:`owner_claim_key` and :func:`owner_verdict` describe the owner's
  labels, which the ledger keeps under a kind per question so an admission
  bar is read in the store. The per-claim episode question is
  labelled one claim at a time.

An edit to either claim changes its content hash and misses the record, and a
prompt change misses too. Pure: no I/O, no logging.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from particles.core.duplicate_key import content_hash
from particles.core.rung_ladder import BARS, Bar, QuestionKind

__all__ = [
    "OWNER_KIND_PREFIX",
    "OWNER_STAMP",
    "RUNG_KIND_PREFIX",
    "LabelSet",
    "ProbeKind",
    "VerdictKey",
    "is_claim_question",
    "owner_claim_key",
    "owner_key",
    "owner_kind",
    "owner_verdict",
    "prompt_hash",
    "remembered_clear",
    "rung_kind",
    "subject_link_key",
    "verdict_key",
]

#: ``(hash_a, hash_b)``: the two claims' content hashes, in key order.
VerdictKey = tuple[str, str]


class ProbeKind(StrEnum):
    """Which pairwise question a recorded verdict answers."""

    #: The census probe: can both claims be true at once.
    CONTRADICTION = "contradiction"
    #: The second, context-rich reading of a census flag.
    SECOND_READING = "second_reading"
    #: The §6.6 reconcile probe the backlog sweeps ask first.
    RECONCILE_CONTRADICTION = "reconcile_contradiction"
    #: The update-slot probe: does the later claim give the earlier one's slot a
    #: new value. Directional.
    UPDATE_SLOT = "update_slot"
    #: The subject-link judge: which of a name's Wikidata candidates the claim
    #: means, or none. Keyed on the name and claim, then the
    #: candidate set, by :func:`subject_link_key`; its answer is a QID, not a
    #: yes or no.
    SUBJECT_LINK = "subject_link"
    #: The duplicate judge's reading of a restatement pair: is the new
    #: generation's candidate the same claim as the earlier generation's?
    #: ``True`` is ``SAME``, ``False`` is ``DIFFERENT``; an
    #: abstention is not recorded.
    DUPLICATE = "duplicate"

    @property
    def symmetric(self) -> bool:
        """True when the question does not depend on which claim is asked first."""
        return self in _SYMMETRIC


_SYMMETRIC = frozenset(
    {
        ProbeKind.CONTRADICTION,
        ProbeKind.SECOND_READING,
        ProbeKind.RECONCILE_CONTRADICTION,
        ProbeKind.DUPLICATE,
    }
)


#: The ``probe_kind`` prefix of a deterministic rung's ledger rows.
RUNG_KIND_PREFIX = "rung:"


def rung_kind(name: str) -> str:
    """The ledger kind a deterministic rung's verdicts are recorded under: one per rung.

    A model rung records under its probe's own :class:`ProbeKind`; every other
    rung under ``rung:<name>``, so each rung's rows are its own record set.
    """
    kind = f"{RUNG_KIND_PREFIX}{name}"
    if len(kind) > 32:
        raise ValueError(f"rung name too long for the ledger: {name!r}")
    return kind


#: The ``probe_kind`` prefix of the owner's labels.
OWNER_KIND_PREFIX = "owner:"

#: The stamp every owner label carries, as a rung stamp: the operator, at version 1.
OWNER_STAMP = "operator@1"

#: The questions an owner label may answer, with each one's vocabulary.
#: A spelling the labelling sheets use is folded onto its verdict.
_OWNER_VOCABULARY: dict[QuestionKind, dict[str, str]] = {
    QuestionKind.CONTRADICTION: {"yes": "yes", "y": "yes", "no": "no", "n": "no"},
    QuestionKind.DUPLICATE: {
        "same": "same",
        "y": "same",
        "yes": "same",
        "different": "different",
        "n": "different",
        "no": "different",
        # The identifier sheet's third answer: one claim updates the other,
        # which is two claims to the duplicate question.
        "update": "different",
    },
    QuestionKind.UPDATE: {"different": "different", "changes": "changes", "fixed": "fixed"},
    QuestionKind.ENTAILMENT: {
        "entailed": "entailed",
        "y": "entailed",
        "yes": "entailed",
        "not_entailed": "not_entailed",
        "n": "not_entailed",
        "no": "not_entailed",
    },
    # "Is this claim about nothing but its session's moment?":
    # yes is the ladder's ``session_bound``, no its ``standing``.
    QuestionKind.EPISODE: {
        "session_bound": "session_bound",
        "y": "session_bound",
        "yes": "session_bound",
        "standing": "standing",
        "n": "standing",
        "no": "standing",
    },
    # The stitch questions: one entity, and names without linking.
    QuestionKind.SUBJECT_IDENTITY: {"yes": "yes", "y": "yes", "no": "no", "n": "no"},
    QuestionKind.SUBJECT_MENTION: {"yes": "yes", "y": "yes", "no": "no", "n": "no"},
    # "Does the candidate add nothing to the told sentence?":
    # yes is ``told``, no is ``not_told``.
    QuestionKind.TOLD: {
        "told": "told",
        "y": "told",
        "yes": "told",
        "not_told": "not_told",
        "n": "not_told",
        "no": "not_told",
    },
    # "Does this passage of the source state the claim?": yes is
    # ``stated``; no and unsure are both ``not_stated``.
    QuestionKind.STATED: {
        "stated": "stated",
        "y": "stated",
        "yes": "stated",
        "not_stated": "not_stated",
        "n": "not_stated",
        "no": "not_stated",
        "unsure": "not_stated",
        "?": "not_stated",
    },
}

#: The pair questions whose first claim is not interchangeable with the
#: second: the update question (earlier, later), the told question
#: (candidate, told sentence) and the stated question (claim, passage).
_DIRECTIONAL_QUESTIONS = frozenset({QuestionKind.UPDATE, QuestionKind.TOLD, QuestionKind.STATED})

#: The questions asked of one claim, not of a pair: their labels are keyed by
#: :func:`owner_claim_key`.
_CLAIM_QUESTIONS = frozenset({QuestionKind.EPISODE})

#: The longest label-set tag the ledger's version column holds.
_TAG_MAX = 128


def is_claim_question(question: QuestionKind) -> bool:
    """Whether ``question`` is asked of one claim (the episode question), not of a pair."""
    return question in _CLAIM_QUESTIONS


def owner_kind(question: QuestionKind) -> str:
    """The ledger kind the owner's labels of one question are recorded under.

    The kind carries the question, so a rung is only ever scored against labels
    of the question it answers. Raises ``ValueError`` for a question with no
    owner vocabulary.
    """
    if question not in _OWNER_VOCABULARY:
        raise ValueError(f"the {question} question takes no owner label")
    return f"{OWNER_KIND_PREFIX}{question.value}"


def owner_verdict(question: QuestionKind, label: str) -> str:
    """The owner's label as a verdict of ``question``'s vocabulary.

    Accepts the vocabulary's own values and the sheets' spellings (``y``,
    ``n``, ``update``), case and surrounding space ignored. Raises
    ``ValueError`` for anything else, and for a question with no owner kind.
    """
    owner_kind(question)
    folded = _OWNER_VOCABULARY[question].get(label.strip().lower())
    if folded is None:
        raise ValueError(f"not a {question} label: {label!r}")
    return folded


def owner_key(question: QuestionKind, content_a: str, content_b: str) -> VerdictKey:
    """The key an owner label of two claims is recorded under.

    The same key the question's rung and probe rows use: the two content
    hashes, sorted unless the question is directional (the update question,
    whose first claim is the earlier one, and the told question, whose first
    is the candidate).
    """
    owner_kind(question)
    if question in _CLAIM_QUESTIONS:
        raise ValueError(f"the {question} question is asked of one claim; use owner_claim_key")
    a, b = content_hash(content_a), content_hash(content_b)
    if question not in _DIRECTIONAL_QUESTIONS and b < a:
        a, b = b, a
    return (a, b)


def owner_claim_key(question: QuestionKind, content: str) -> VerdictKey:
    """The key an owner label of one claim is recorded under.

    The claim's content hash, with an empty second hash: a one-claim question
    has no second claim, and no pair's key has an empty half. Raises
    ``ValueError`` for a pair question.
    """
    owner_kind(question)
    if question not in _CLAIM_QUESTIONS:
        raise ValueError(f"the {question} question is asked of a pair; use owner_key")
    return (content_hash(content), "")


@dataclass(frozen=True)
class LabelSet:
    """What one sheet of owner labels measures, and on which bar (§4).

    ``subject`` names the population the sheet was drawn from: a rung's stamp
    for a rung's verdicts (``identifier_cross@1``), or an admission and its
    stratum (``reread.high``). ``audits`` is the verdict the population holds,
    so a label agreeing with it is a correct one. ``bar`` names the bar the
    labels are read on. The three ride the row as its version (:attr:`tag`),
    so a standing is computed from the ledger alone, one per label set.
    """

    subject: str
    audits: str
    bar: str

    def __post_init__(self) -> None:
        # The subject may hold a slash: a reading's stamp names its model, and
        # a model id may (``openrouter:vendor/model``). The tag is split from
        # the right, so only the last two parts must be free of one.
        for part, slash in ((self.subject, True), (self.audits, False), (self.bar, False)):
            if not part or part != part.strip() or ("/" in part and not slash):
                raise ValueError(f"not a label-set part: {part!r}")
        if self.subject.startswith("/") or self.subject.endswith("/"):
            raise ValueError(f"not a label-set part: {self.subject!r}")
        if self.bar not in BARS:
            raise ValueError(f"unknown bar {self.bar!r}; known: {', '.join(sorted(BARS))}")
        if len(self.tag) > _TAG_MAX:
            raise ValueError(f"label set too long for the ledger: {self.tag!r}")

    @property
    def tag(self) -> str:
        """The row's version: ``subject/audits/bar``."""
        return f"{self.subject}/{self.audits}/{self.bar}"

    @property
    def bar_value(self) -> Bar:
        """The compiled-in bar the labels are read on."""
        return BARS[self.bar]

    @classmethod
    def parse(cls, tag: str) -> LabelSet:
        """The label set :attr:`tag` rendered. Raises ``ValueError`` on another shape."""
        parts = tag.rsplit("/", 2)
        if len(parts) != 3:
            raise ValueError(f"not a label-set tag: {tag!r}")
        return cls(*parts)


def prompt_hash(*parts: str) -> str:
    """A short, stable version string for a prompt rendered with placeholders.

    The caller passes every piece of trusted text the probe sends (system turn,
    user template) with the variable parts replaced by fixed placeholders. Any
    change to that text changes the hash.
    """
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]


def verdict_key(kind: ProbeKind, content_a: str, content_b: str) -> VerdictKey:
    """The ordered pair of content hashes ``kind``'s verdict on two claims is keyed on.

    For a directional kind, ``content_a`` is the claim the prompt presents
    first (the earlier claim of an update).
    """
    a, b = content_hash(content_a), content_hash(content_b)
    if kind.symmetric and b < a:
        a, b = b, a
    return (a, b)


def subject_link_key(
    name: str, claim: str, candidates: Sequence[tuple[str, str, str]]
) -> VerdictKey:
    """The key a subject-link verdict is recorded under.

    ``hash_a`` covers the name and the claim text together, and ``hash_b`` the
    candidate set: each candidate's ``(id, label, description)`` in search-rank
    order, since the judge is shown them in that order. A changed claim, a
    changed search response, or a reordered one misses the record.
    """
    hash_a = content_hash(f"{name}\x1f{claim}")
    rendered = "\x1e".join("\x1f".join(candidate) for candidate in candidates)
    hash_b = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    return (hash_a, hash_b)


def remembered_clear(first: bool | None, second: bool | None) -> bool:
    """Whether recorded answers already clear a two-stage pair.

    Both two-stage checks act only when both stages answer YES: the census
    reports a flag only once a second reading confirms it, and the update sweep
    demotes only when the contradiction probe and the slot probe agree. A
    recorded NO from either stage therefore clears the pair, whatever the other
    stage would say now. ``None`` means no answer is recorded. For a one-stage
    check, pass ``second=None``.
    """
    return first is False or second is False
