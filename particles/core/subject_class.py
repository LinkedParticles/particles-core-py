# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
"""A subject's class, read at read time from its stored class and its authority link.

A Wikidata-linked subject's class is its item's instance-of (``P31``), read
from the per-item class cache and never written to the subject.
This module holds the pure half: what the cache row says, which reference a
subject's class is read through, and the reading a reader shows. The gather
(the cache rows and the subjects' references) is ``operations/subject_classes.py``.

A stored ``subject_class`` always wins the effective class, and the Wikidata
class is still returned beside it. A class is read only through
an adopted link, one at or above ``subjects.wikidata_link_suppress_threshold``,
and two adopted links to different items give no class (§4).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict

from particles.core.schema import ExternalRef, LinkBand
from particles.core.vocabulary_report import link_band

#: The CURIE prefix of a Wikidata class value; bound to
#: ``http://www.wikidata.org/entity/``.
WIKIDATA_CLASS_PREFIX = "wd:"

#: The external-reference namespace the Wikidata authority writes.
WIKIDATA_NAMESPACE = "wikidata"

#: Ids per ``wbgetentities`` call, the API's own ceiling for an anonymous client.
WBGETENTITIES_BATCH = 50


class CacheState(StrEnum):
    """What the last fetch of an item found."""

    #: The item exists; its truthy ``P31`` values are stored (possibly none).
    OK = "ok"
    #: The item was deleted or redirected to another item: no class is served.
    GONE = "gone"


class ClassReason(StrEnum):
    """Why a subject has no Wikidata class."""

    NO_LINK = "no_link"
    BELOW_FLOOR = "below_floor"
    AMBIGUOUS = "ambiguous"
    NOT_FETCHED = "not_fetched"
    NO_P31 = "no_p31"
    GONE = "gone"


class ClassOrigin(StrEnum):
    """Where a subject's effective class comes from."""

    STORED = "stored"
    WIKIDATA = "wikidata"


class ClassCacheEntry(BaseModel):
    """One cached item: its truthy ``P31`` values in statement order."""

    model_config = ConfigDict(frozen=True)

    qid: str
    classes: tuple[str, ...] = ()
    revision_id: int | None = None
    state: CacheState = CacheState.OK
    fetched_at: datetime


class SubjectClassReading(BaseModel):
    """A subject's stored class, its Wikidata class, and the effective class.

    ``wikidata`` is the first cached ``P31`` value as a ``wd:`` CURIE, or
    ``None`` with ``wikidata_reason`` saying why. ``link_confidence`` and
    ``link_band`` describe the link the class was read through, and
    ``fetched_at`` / ``expired`` the cache row it came from.
    """

    model_config = ConfigDict(frozen=True)

    stored: str | None = None
    wikidata: str | None = None
    wikidata_reason: ClassReason | None = None
    qid: str | None = None
    link_confidence: float | None = None
    link_band: LinkBand | None = None
    fetched_at: datetime | None = None
    expired: bool = False

    @property
    def effective(self) -> str | None:
        """The stored class when there is one, otherwise the Wikidata class."""
        return self.stored if self.stored else self.wikidata

    @property
    def origin(self) -> ClassOrigin | None:
        """Where the effective class comes from, or ``None`` when there is none."""
        if self.stored:
            return ClassOrigin.STORED
        if self.wikidata:
            return ClassOrigin.WIKIDATA
        return None

    def matches(self, value: str) -> bool:
        """Whether a class filter on ``value`` selects this subject."""
        return value in (self.stored, self.wikidata)


def normalise_qid(external_id: str) -> str | None:
    """The ``Q…`` key of a stored Wikidata id, which may be ``Q42`` or ``42``."""
    text = external_id.strip()
    if text[:1] in ("Q", "q"):
        text = text[1:]
    return f"Q{text}" if text.isdigit() else None


def class_curie(qid: str) -> str:
    """The class value of an item id: ``Q5`` → ``wd:Q5``."""
    return f"{WIKIDATA_CLASS_PREFIX}{qid}"


def qid_of_class(value: str) -> str | None:
    """The item id a ``wd:`` class value names, or ``None`` for another namespace."""
    if not value.startswith(WIKIDATA_CLASS_PREFIX):
        return None
    return normalise_qid(value[len(WIKIDATA_CLASS_PREFIX) :])


def adopted_qids(refs: Iterable[ExternalRef], floor: float) -> set[str]:
    """The distinct Wikidata items a subject's adopted links name."""
    found: set[str] = set()
    for ref in refs:
        if ref.namespace != WIKIDATA_NAMESPACE or ref.confidence < floor:
            continue
        qid = normalise_qid(ref.id)
        if qid is not None:
            found.add(qid)
    return found


def truthy_p31(entity: Mapping[str, Any]) -> tuple[str, ...]:
    """An entity's truthy instance-of values, in Wikidata's statement order.

    Truthy is the best rank present: the ``preferred`` statements when there
    are any, otherwise the ``normal`` ones. A ``deprecated`` statement never
    counts. A statement with no item value (``somevalue``, ``novalue``) is
    skipped.
    """
    claims = entity.get("claims")
    statements = claims.get("P31", []) if isinstance(claims, Mapping) else []
    if not isinstance(statements, Sequence):
        return ()
    ranked = [s for s in statements if isinstance(s, Mapping)]
    preferred = [s for s in ranked if s.get("rank") == "preferred"]
    chosen = preferred or [s for s in ranked if s.get("rank", "normal") == "normal"]
    values: list[str] = []
    for statement in chosen:
        snak = statement.get("mainsnak")
        if not isinstance(snak, Mapping) or snak.get("snaktype", "value") != "value":
            continue
        datavalue = snak.get("datavalue")
        value = datavalue.get("value") if isinstance(datavalue, Mapping) else None
        qid = value.get("id") if isinstance(value, Mapping) else None
        if isinstance(qid, str) and normalise_qid(qid) and qid not in values:
            values.append(qid)
    return tuple(values)


def is_expired(entry: ClassCacheEntry, *, ttl_days: float, now: datetime) -> bool:
    """Whether a cache row is past its refetch age; ``ttl_days`` 0 never expires."""
    if ttl_days <= 0:
        return False
    return now - entry.fetched_at >= timedelta(days=ttl_days)


def read_class(
    stored: str | None,
    refs: Iterable[ExternalRef],
    cache: Mapping[str, ClassCacheEntry],
    *,
    floor: float,
    ttl_days: float,
    now: datetime,
) -> SubjectClassReading:
    """A subject's class reading from its stored class, its links and the cache."""
    stored = stored or None
    wikidata_refs = [r for r in refs if r.namespace == WIKIDATA_NAMESPACE]
    if not wikidata_refs:
        return SubjectClassReading(stored=stored, wikidata_reason=ClassReason.NO_LINK)
    adopted = [r for r in wikidata_refs if r.confidence >= floor and normalise_qid(r.id)]
    if not adopted:
        return SubjectClassReading(stored=stored, wikidata_reason=ClassReason.BELOW_FLOOR)
    qids = {normalise_qid(r.id) for r in adopted}
    if len(qids) > 1:
        return SubjectClassReading(stored=stored, wikidata_reason=ClassReason.AMBIGUOUS)
    ref = max(adopted, key=lambda r: r.confidence)
    qid = normalise_qid(ref.id)
    assert qid is not None  # filtered above
    base: dict[str, Any] = {
        "stored": stored,
        "qid": qid,
        "link_confidence": ref.confidence,
        "link_band": link_band(ref.confidence, floor),
    }
    entry = cache.get(qid)
    if entry is None:
        return SubjectClassReading(**base, wikidata_reason=ClassReason.NOT_FETCHED)
    base["fetched_at"] = entry.fetched_at
    base["expired"] = is_expired(entry, ttl_days=ttl_days, now=now)
    if entry.state == CacheState.GONE:
        return SubjectClassReading(**base, wikidata_reason=ClassReason.GONE)
    if not entry.classes:
        return SubjectClassReading(**base, wikidata_reason=ClassReason.NO_P31)
    return SubjectClassReading(**base, wikidata=class_curie(entry.classes[0]))


def plan_fetch(
    linked: Iterable[str],
    cache: Mapping[str, ClassCacheEntry],
    label_missing: Iterable[str],
    *,
    ttl_days: float,
    now: datetime,
    cap: int,
) -> tuple[list[str], list[str], list[str], int]:
    """Which items one fill run fetches, under its cap.

    Returns the item ids to fetch classes for (missing rows first, then
    expired rows oldest fetch first), the class items to fetch labels for,
    the expired ids among the first list, and how many were left for the next
    run. Missing class rows come first, then missing class labels, then
    expired rows; the cap counts items of all three.
    """
    linked_set = sorted(set(linked))
    missing = [qid for qid in linked_set if qid not in cache]
    expired_entries = sorted(
        (
            cache[qid]
            for qid in linked_set
            if qid in cache and is_expired(cache[qid], ttl_days=ttl_days, now=now)
        ),
        key=lambda e: (e.fetched_at, e.qid),
    )
    expired = [e.qid for e in expired_entries]
    labels = sorted(set(label_missing))
    budget = max(cap, 0)
    take_missing = missing[:budget]
    budget -= len(take_missing)
    take_labels = labels[:budget]
    budget -= len(take_labels)
    take_expired = expired[:budget]
    left = (
        len(missing)
        - len(take_missing)
        + len(labels)
        - len(take_labels)
        + len(expired)
        - len(take_expired)
    )
    return take_missing + take_expired, take_labels, take_expired, left
