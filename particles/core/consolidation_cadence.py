# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Pure cadence decisions of the consolidation cycle.

The cycle reads its own run records, decides whether a run or a pass is due,
and applies the decision. The reading and the applying are I/O in
``particles.operations.consolidation``; the deciding is here, over plain
values, so each rule is testable without a store (D2):

* :func:`is_due` is the ``--if-due`` guard: the whole cycle runs when the last
  successful run completed at least ``consolidation.min_interval_hours`` ago
  (lifted from the orchestrator).
* :func:`decide_census` is the census cadence: pass 3 runs when the last
  census started at least ``consolidation.census.interval_hours`` ago, and
  otherwise the run discloses when it last ran and when it is next due.
* :func:`is_due_at_slot` is the ``--if-due`` guard when
  ``consolidation.run_at`` is set: a run is due once the most
  recent set time (the *slot*) has passed and no run started in the claim
  window that opens :data:`SLOT_CLAIM_WINDOW` before it. A run serves the
  slot :func:`served_slot` names, so a host asleep at the set time catches up
  on waking and returns to the set time the next night.

The slot functions take the zone as a ready ``tzinfo``; the shell builds it
from ``consolidation.time_zone``, since loading a zone reads tz data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo

from particles.config import RUN_AT_FORM

#: How early a run may start and still find the census due. A scheduler that
#: fires a few seconds or minutes earlier than it did a week ago would
#: otherwise slip the census to the following night, every week.
CENSUS_DRIFT_TOLERANCE = timedelta(hours=1)

#: How long before a slot a run may start and still serve it.
#: Half the 24-hour period, so a run serves whichever slot is nearer, and two
#: scheduled runs always start more than this far apart.
SLOT_CLAIM_WINDOW = timedelta(hours=12)

#: How far past a slot the daemon's tick lands, so the slot has passed when
#: the guard reads the clock.
SLOT_TICK_MARGIN = timedelta(seconds=1)


def is_due(last_completed: datetime | None, now: datetime, min_interval_hours: float) -> bool:
    """Whether the cycle is due under ``--if-due``.

    A store with no successful run on record is always due.
    """
    if last_completed is None:
        return True
    return now - last_completed >= timedelta(hours=min_interval_hours)


def parse_run_at(value: str) -> time:
    """The wall-clock time ``consolidation.run_at`` names, from ``"HH:MM"`` (24-hour).

    Raises:
        ValueError: when ``value`` is not two-digit hours 00 to 23, a colon,
            and two-digit minutes 00 to 59.
    """
    match = RUN_AT_FORM.match(value)
    if match is None:
        raise ValueError(f"consolidation.run_at must be HH:MM on a 24-hour clock, got {value!r}")
    return time(int(match.group(1)), int(match.group(2)))


def _wall(at: datetime, zone: tzinfo) -> datetime:
    """``at``'s wall-clock reading in ``zone``, without the zone."""
    return at.astimezone(zone).replace(tzinfo=None)


def slot_on(day: date, run_at: time, zone: tzinfo) -> datetime:
    """The instant, in UTC, at which ``zone``'s wall clock reads ``run_at`` on ``day``.

    A wall time the zone repeats (fall back) resolves to its first occurrence.
    One the zone skips (spring forward) resolves to the first instant after
    the gap, the transition itself.
    """
    wall = datetime.combine(day, run_at)
    first = wall.replace(tzinfo=zone, fold=0).astimezone(UTC)
    if _wall(first, zone) == wall:
        return first
    # In a gap, fold=1 reads the wall time with the offset after the
    # transition and lands before it; the transition is the first instant
    # from there whose wall reading is at or past the requested time.
    at = wall.replace(tzinfo=zone, fold=1).astimezone(UTC)
    while at < first and _wall(at, zone) < wall:
        at += timedelta(minutes=1)
    return at


def _slots_around(at: datetime, run_at: time, zone: tzinfo) -> list[datetime]:
    """The slots on the local days from two before ``at`` to two after, in order."""
    day = at.astimezone(zone).date()
    return [slot_on(day + timedelta(days=offset), run_at, zone) for offset in range(-2, 3)]


def last_slot(now: datetime, run_at: time, zone: tzinfo) -> datetime:
    """The most recent slot at or before ``now``."""
    return max(s for s in _slots_around(now, run_at, zone) if s <= now)


def next_slot(after: datetime, run_at: time, zone: tzinfo) -> datetime:
    """The first slot strictly after ``after``."""
    return min(s for s in _slots_around(after, run_at, zone) if s > after)


def served_slot(started: datetime, run_at: time, zone: tzinfo) -> datetime:
    """The slot a run that started at ``started`` serves.

    The latest slot whose claim window has opened by ``started``: the slot
    nearest the start, a later one on a tie. This is the slot the due rule
    counts the run against, and the one the run record names.
    """
    return max(s for s in _slots_around(started, run_at, zone) if s - SLOT_CLAIM_WINDOW <= started)


def is_due_at_slot(
    last_started: datetime | None, now: datetime, run_at: time, zone: tzinfo
) -> bool:
    """Whether the cycle is due under ``--if-due`` with ``consolidation.run_at`` set.

    Due when the most recent slot has passed and no successful run started in
    its claim window, which opens :data:`SLOT_CLAIM_WINDOW` before the slot. A
    store with no successful run on record is always due.
    """
    if last_started is None:
        return True
    return last_started < last_slot(now, run_at, zone) - SLOT_CLAIM_WINDOW


def next_due_slot(last_started: datetime, run_at: time, zone: tzinfo) -> datetime:
    """The slot the next scheduled run is due at, after a run that started at ``last_started``."""
    return next_slot(served_slot(last_started, run_at, zone), run_at, zone)


def seconds_until_tick(now: datetime, tick_seconds: float, run_at: time, zone: tzinfo) -> float:
    """How long the daemon's consolidation tick sleeps.

    The tick interval, cut short so the tick lands just after the next slot.
    Never longer than the tick, so a host whose clock stopped while it slept
    still catches up within one tick of waking.
    """
    until = (next_slot(now, run_at, zone) + SLOT_TICK_MARGIN - now).total_seconds()
    return max(1.0, min(tick_seconds, until))


def schedule_warnings(
    *, run_at: str | None, min_interval_hours: int, default_min_interval_hours: int
) -> list[str]:
    """What ``config validate`` and ``hook doctor`` say about the schedule settings.

    Empty when ``run_at`` is unset or the settings are coherent.
    """
    if run_at is None or min_interval_hours == default_min_interval_hours:
        return []
    return [
        f"consolidation.run_at is set, so consolidation.min_interval_hours "
        f"({min_interval_hours}) has no effect: a scheduled run is due at the set time, "
        "and two scheduled runs start more than twelve hours apart."
    ]


@dataclass(frozen=True)
class CensusDecision:
    """Whether pass 3 runs this cycle, and what the report says if it does not.

    ``last_ran`` and ``next_due`` are disclosed either way. ``reason`` is
    ``None`` when the census runs and the disclosure text when it is skipped.
    """

    run: bool
    reason: str | None = None
    last_ran: datetime | None = None
    next_due: datetime | None = None


def decide_census(
    *,
    enabled: bool,
    interval_hours: int,
    last_ran: datetime | None,
    now: datetime,
    store_wide: bool = False,
) -> CensusDecision:
    """Decide whether the census runs on this cycle.

    Args:
        enabled: ``consolidation.census.enabled``. Off skips the census on
            every run, a ``store_wide`` request included: the switch is the
            operator's standing decision, the flag a single run's.
        interval_hours: ``consolidation.census.interval_hours``; ``0`` runs the
            census on every cycle.
        last_ran: when the last census on this store counts as having run,
            from its run record: its start, or with ``consolidation.run_at``
            set the slot its run served, so a late run does not move the
            census. ``None`` when none is on record; a store
            with no census on record always runs one.
        now: the decision instant.
        store_wide: the run asked for ``--scope store``, the deliberate
            whole-store census. It runs regardless of the
            interval.
    """
    if not enabled:
        return CensusDecision(
            run=False,
            reason="consolidation.census.enabled is false",
            last_ran=last_ran,
        )
    if last_ran is None:
        return CensusDecision(run=True)
    next_due = last_ran + timedelta(hours=interval_hours)
    if store_wide or now + CENSUS_DRIFT_TOLERANCE >= next_due:
        return CensusDecision(run=True, last_ran=last_ran, next_due=next_due)
    return CensusDecision(
        run=False,
        reason=(
            f"census skipped: last ran {last_ran:%Y-%m-%d %H:%M} UTC, "
            f"next due {next_due:%Y-%m-%d %H:%M} UTC "
            f"(consolidation.census.interval_hours = {interval_hours})"
        ),
        last_ran=last_ran,
        next_due=next_due,
    )
