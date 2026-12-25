# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0
"""Whether attribution has starved the nightly update sweep.

The consolidation cycle's update pass gathers same-subject pairs and refuses,
before any probe, those whose lineage and dates do not qualify. In the
``multi`` regime a pair with no common author, contributor set or owner harvest
is refused, and a store whose every source is anonymous then
probes nothing, which a run record cannot tell from a quiet store. Each run
records its gather's counts; this module reads a run's counts, and
the run records before it, and decides whether the sweep is starved.

* :func:`classify_run` reads one run record's payload: ``STARVED`` (the pass ran,
  qualified no pair, and attribution refused at least one), ``FED`` (the pass
  qualified a pair), ``UNKNOWN`` (a record written before the counts existed),
  or ``NEUTRAL`` (the pass did not run, or its gather reached no pair).
* :func:`decide_streak` walks the runs newest first. ``FED`` and ``UNKNOWN`` end
  the streak, ``NEUTRAL`` neither extends nor ends it, and several runs on one
  UTC day count as that day once. A neutral newest run carries the previous
  run's ``update_starved`` block forward unchanged, so the newest record always
  says whether the streak stands.

The I/O (reading the run records, writing the block) is
``particles.operations.update_starvation``. Nothing here changes what the
sweep does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

#: The run record's key for the streak block.
PAYLOAD_KEY = "update_starved"

#: The name of the update pass in a run record's ``passes`` list.
UPDATE_PASS = "reconcile_updates"


class RunState(StrEnum):
    """What one run record says about the update sweep."""

    STARVED = "starved"
    FED = "fed"
    NEUTRAL = "neutral"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RunReading:
    """One run record, reduced to what the streak rule reads."""

    completed_at: datetime
    state: RunState
    #: The record's own ``update_starved`` block, when it carries one.
    carried: StarvedStreak | None = None


@dataclass(frozen=True)
class StarvedStreak:
    """The ``update_starved`` block: how long the streak is, and when it began.

    ``since`` is the ``completed_at`` of the first starved run of the unbroken
    streak, and stays fixed for the streak's life. ``days`` is the streak's full
    length in UTC days, not capped at the window.
    """

    days: int
    since: datetime

    def payload(self) -> dict[str, Any]:
        """The run record's JSON form."""
        return {"days": self.days, "since": _iso(self.since)}

    @classmethod
    def from_payload(cls, block: object) -> StarvedStreak | None:
        """Read a recorded block back; ``None`` when it is absent or malformed."""
        if not isinstance(block, Mapping):
            return None
        days, since = block.get("days"), block.get("since")
        if not isinstance(days, int) or isinstance(days, bool) or days < 1:
            return None
        if not isinstance(since, str):
            return None
        try:
            parsed = datetime.fromisoformat(since)
        except ValueError:
            return None
        return cls(days=days, since=_aware(parsed))


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _iso(moment: datetime) -> str:
    return _aware(moment).astimezone(UTC).isoformat()


def _count(census: Mapping[str, Any], key: str) -> int | None:
    value = census.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def update_pass_ran(payload: Mapping[str, Any]) -> bool:
    """Whether the run's update pass ran to the end (status ``ran``)."""
    passes = payload.get("passes")
    if not isinstance(passes, list):
        return False
    for entry in passes:
        if isinstance(entry, Mapping) and entry.get("name") == UPDATE_PASS:
            return entry.get("status") == "ran"
    return False


def classify_run(payload: Mapping[str, Any]) -> RunState:
    """What one run record's payload says about the update sweep.

    A run that skipped the pass (switched off, degraded, out of budget, or an
    interactive audit, which never runs it) is neutral. A run that ran it but
    whose record predates the counts is unknown, which ends a streak since it
    cannot say. A gather that reached no pair is neutral. A gather that
    qualified a pair (``update_gathered_pairs - update_order_declined > 0``) is
    fed. A gather that qualified none and had at least one pair refused by
    attribution alone is starved. One whose refusals were all for another
    reason qualified nothing but was not starved by attribution, so it is
    neutral.
    """
    if not update_pass_ran(payload):
        return RunState.NEUTRAL
    census = payload.get("census")
    if not isinstance(census, Mapping):
        return RunState.UNKNOWN
    gathered = _count(census, "update_gathered_pairs")
    declined = _count(census, "update_order_declined")
    attribution = _count(census, "update_attribution_declined")
    if gathered is None or declined is None or attribution is None:
        return RunState.UNKNOWN
    if gathered == 0:
        return RunState.NEUTRAL
    if gathered - declined > 0:
        return RunState.FED
    if attribution > 0:
        return RunState.STARVED
    return RunState.NEUTRAL


def reading_of(payload: Mapping[str, Any], completed_at: datetime) -> RunReading:
    """One run record as the streak rule reads it."""
    return RunReading(
        completed_at=_aware(completed_at),
        state=classify_run(payload),
        carried=StarvedStreak.from_payload(payload.get(PAYLOAD_KEY)),
    )


def decide_streak(
    current: RunReading,
    prior: Sequence[RunReading],
    *,
    window_days: int,
) -> StarvedStreak | None:
    """The ``update_starved`` block the current run records, or ``None``.

    ``prior`` is the earlier run records, newest first. A neutral current run
    carries the newest prior record's block forward unchanged (``None`` when it
    has none). Otherwise the block is written only while the streak holds: the
    starved runs since the last fed or unknown run cover at least
    ``window_days`` UTC days. A day on which a fed run closed the earlier streak
    is not counted, since a run that qualified a pair breaks its day.

    The newest prior record that carries a block summarises the streak before
    it: its ``since`` is kept, and only the starved days after its own UTC day
    are added to its ``days``. So a streak longer than the history read keeps
    its start, and no day is counted twice.
    """
    if current.state is RunState.NEUTRAL:
        return prior[0].carried if prior else None
    if current.state is not RunState.STARVED:
        return None
    starved = [current.completed_at]
    carrier: RunReading | None = None
    broken_day: date | None = None
    for reading in prior:
        if reading.state in (RunState.FED, RunState.UNKNOWN):
            if reading.state is RunState.FED:
                broken_day = _day(reading.completed_at)
            break
        if reading.carried is not None:
            carrier = reading
            break
        if reading.state is RunState.STARVED:
            starved.append(reading.completed_at)
    if carrier is not None and carrier.carried is not None:
        after = {_day(m) for m in starved if _day(m) > _day(carrier.completed_at)}
        total = carrier.carried.days + len(after)
        if total < max(1, window_days):
            return None  # the window was raised past the streak since
        return StarvedStreak(days=total, since=carrier.carried.since)
    days = {_day(moment) for moment in starved} - {broken_day}
    if len(days) < max(1, window_days):
        return None
    return StarvedStreak(days=len(days), since=min(starved))


def _day(moment: datetime) -> date:
    return moment.astimezone(UTC).date()
