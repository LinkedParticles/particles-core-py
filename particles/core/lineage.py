# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""What replaced a retired claim: the lineage table and the pure decision.

A claim retired as replaced records its successor in one of two places: the
``supersedes`` pointer on a successor minted in the same transaction, or the
payload of the event that retired it. Which place depends on how it was
retired, so :data:`LINEAGE_ROUTES` names, for each retirement that replaces a
claim, the status and reason it leaves, whether a pointer can name its
successor, and the event types and payload keys that do. A reindex retires a
whole generation and has no per-claim successor, so its route
names none by design.

:func:`decide_successors` takes plain values: the asked claim's status and
reason, the ids of the rows whose pointer names it (newest first), and the
events that reference it (newest first). It returns a :class:`Lineage`.
Nothing here is stored; the gather is ``operations/lineage.py``.

Event types are named by their string values, since the event store is an
Engine module this package cannot import; ``tests/test_lineage.py`` checks
each against ``OperatorEventType``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from particles.core.status import Status, StatusReason


class LineageBasis(StrEnum):
    """Where a :class:`Lineage` found its answer."""

    #: A row's ``supersedes`` names the claim.
    POINTER = "pointer"
    #: The event that retired the claim names its successor; no pointer does.
    EVENT = "event"
    #: The claim's retirement has no successor by design (a reindex, a
    #: retraction, a demotion that replaces nothing).
    NONE_BY_DESIGN = "none_by_design"
    #: The claim's route promises a successor, but no record names one.
    NONE = "none"


@dataclass(frozen=True)
class EventRoute:
    """One event type that names a retired claim's successor, and the keys it uses.

    ``retired_key`` holds the retired claim's id (a list of ids when
    ``retired_is_list``). ``successor_keys`` are read in order and the first
    non-empty string wins; an empty tuple means the event names the successor
    only in its refs, so the pointer carries the route. ``when`` restricts the
    event to payloads whose key holds one of the listed values.
    """

    event_type: str
    retired_key: str
    successor_keys: tuple[str, ...]
    retired_is_list: bool = False
    when: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def successor(self, retired_id: str, payload: Mapping[str, Any]) -> str | None:
        """The successor this event names for ``retired_id``, or ``None``."""
        named = payload.get(self.retired_key)
        if self.retired_is_list:
            if not isinstance(named, list) or retired_id not in named:
                return None
        elif named != retired_id:
            return None
        for key, allowed in self.when.items():
            if payload.get(key) not in allowed:
                return None
        for key in self.successor_keys:
            value = payload.get(key)
            if isinstance(value, str) and value and value != retired_id:
                return value
        return None


@dataclass(frozen=True)
class LineageRoute:
    """How one kind of retirement records the claim that replaced it."""

    #: The route's name, as :attr:`Lineage.route` reports it.
    name: str
    #: The statuses this reason leaves a replaced claim in.
    statuses: frozenset[Status]
    #: Whether a successor's ``supersedes`` can name the claim.
    pointer: bool
    #: The events that can name the successor, read newest first.
    events: tuple[EventRoute, ...] = ()
    #: True when the route has no per-claim successor at all.
    none_by_design: bool = False


PARTICLE_SUPERSEDED = "PARTICLE_SUPERSEDED"
ABSTRACTION_RETIRED = "ABSTRACTION_RETIRED"
INCONSISTENCY_CLOSED = "INCONSISTENCY_CLOSED"
RETIREMENT_RESTORED = "RETIREMENT_RESTORED"
DEPENDENT_CLAIM_EXAMINED = "DEPENDENT_CLAIM_EXAMINED"
UPDATE_SUPERSESSION = "UPDATE_SUPERSESSION"
DOCUMENT_SUPERSESSION = "DOCUMENT_SUPERSESSION"
TRUST_SUPERSESSION = "TRUST_SUPERSESSION"
DUPLICATES_MERGED = "DUPLICATES_MERGED"

_SUPERSEDED = frozenset({Status.SUPERSEDED})
_STALE = frozenset({Status.PROVENANCE_STALE})

#: Each retirement that replaces a claim, keyed by the reason it records. The
#: keys were read from each writer (§ Decision): the agent and
#: operator supersede (``agent_write.supersede_belief``), the abstraction
#: refresh (``abstraction._record_retirement``), a held claim's return
#: (``_quarantine.restore_held_claim`` via ``held_release`` and
#: ``contradiction_disclosure``), a restore (``retirement_restore``), the
#: re-anchor pass (``reanchor._record``), rung 2.5 and its sweeps
#: (``plan_update_event``), the document sweep and the trust rung
#: (``plan_retirement_event``),
#: the duplicate merges (``links_suggest``, ``reread_merge``) and reindex.
LINEAGE_ROUTES: Mapping[StatusReason, LineageRoute] = {
    StatusReason.EXPLICIT_SUPERSESSION: LineageRoute(
        name="explicit",
        statuses=_SUPERSEDED,
        pointer=True,
        events=(
            # The agent / operator supersede names its successor only in refs.
            EventRoute(PARTICLE_SUPERSEDED, "supersedes", ()),
            EventRoute(ABSTRACTION_RETIRED, "retired_id", ("successor_id",)),
        ),
    ),
    StatusReason.CONFLICT_RESOLVED: LineageRoute(
        name="held",
        statuses=_SUPERSEDED,
        pointer=True,
        events=(
            EventRoute(INCONSISTENCY_CLOSED, "newcomer", ("successor", "folded_into")),
            EventRoute(RETIREMENT_RESTORED, "retired_id", ("successor_id",)),
        ),
    ),
    StatusReason.SUPERSEDED_BY_REANCHOR: LineageRoute(
        name="reanchor",
        statuses=_SUPERSEDED,
        pointer=True,
        events=(
            EventRoute(
                DEPENDENT_CLAIM_EXAMINED,
                "particle_id",
                ("other_id",),
                when={"outcome": frozenset({"restated", "matched_existing"})},
            ),
        ),
    ),
    StatusReason.SUPERSEDED_BY_UPDATE: LineageRoute(
        name="update",
        statuses=_STALE,
        pointer=True,
        events=(EventRoute(UPDATE_SUPERSESSION, "retired_id", ("winner_id",)),),
    ),
    StatusReason.DOCUMENT_SUPERSEDED: LineageRoute(
        name="document",
        statuses=_STALE,
        pointer=False,
        events=(EventRoute(DOCUMENT_SUPERSESSION, "retired_id", ("winner_id",)),),
    ),
    StatusReason.LOWER_TRUST_SOURCE: LineageRoute(
        name="trust",
        statuses=_STALE,
        pointer=False,
        events=(EventRoute(TRUST_SUPERSESSION, "retired_id", ("winner_id",)),),
    ),
    StatusReason.DUPLICATE_MERGED: LineageRoute(
        name="merge",
        statuses=_SUPERSEDED,
        pointer=False,
        events=(EventRoute(DUPLICATES_MERGED, "superseded", ("survivor",), retired_is_list=True),),
    ),
    StatusReason.SUPERSEDED_BY_REINDEX: LineageRoute(
        name="reindex",
        statuses=_SUPERSEDED,
        pointer=False,
        none_by_design=True,
    ),
}

#: Every event type a route reads, for the gather's one query.
LINEAGE_EVENT_TYPES: tuple[str, ...] = tuple(
    sorted({e.event_type for route in LINEAGE_ROUTES.values() for e in route.events})
)


@dataclass(frozen=True)
class LineageEvent:
    """One event the gather read: its type and payload."""

    event_type: str
    payload: Mapping[str, Any]


@dataclass(frozen=True)
class Lineage:
    """What replaced one retired claim, and where that answer came from."""

    successors: tuple[str, ...]
    basis: LineageBasis
    #: The route's name, or ``""`` for a retirement that replaces nothing.
    route: str = ""

    @property
    def first(self) -> str | None:
        """The successor a single-answer reader shows, or ``None``."""
        return self.successors[0] if self.successors else None


def route_for(status: Status, reason: StatusReason | None) -> LineageRoute | None:
    """The route a claim's current status and reason name, or ``None``.

    An unknown reason names no route: the lookup reads only the
    pointer for it, and the gap finding never counts it.
    """
    if reason is None:
        return None
    route = LINEAGE_ROUTES.get(reason)
    if route is None or status not in route.statuses:
        return None
    return route


def promises_successor(status: Status, reason: StatusReason | None) -> bool:
    """Whether a claim in this state should have a recorded successor."""
    route = route_for(status, reason)
    return route is not None and not route.none_by_design


def decide_successors(
    retired_id: str,
    *,
    status: Status,
    reason: StatusReason | None,
    pointer_ids: Sequence[str],
    events: Sequence[LineageEvent],
) -> Lineage:
    """What replaced ``retired_id``: the pointer first, then its route's events.

    ``pointer_ids`` are the rows whose ``supersedes`` names the claim and
    ``events`` the events referencing it, each newest first. The pointer comes
    first because it was written in the successor's own transaction. A
    successor named by both appears once; one named by only one of them still
    appears, so a disagreement is shown rather than resolved.
    """
    route = route_for(status, reason)
    found: list[str] = [pid for pid in dict.fromkeys(pointer_ids) if pid != retired_id]
    from_pointer = bool(found)
    if route is not None:
        by_type = {e.event_type: e for e in route.events}
        for event in events:
            event_route = by_type.get(event.event_type)
            if event_route is None:
                continue
            successor = event_route.successor(retired_id, event.payload)
            if successor is not None and successor not in found:
                found.append(successor)
    name = route.name if route is not None else ""
    if found:
        basis = LineageBasis.POINTER if from_pointer else LineageBasis.EVENT
        return Lineage(successors=tuple(found), basis=basis, route=name)
    if route is not None and not route.none_by_design:
        return Lineage(successors=(), basis=LineageBasis.NONE, route=name)
    return Lineage(successors=(), basis=LineageBasis.NONE_BY_DESIGN, route=name)
