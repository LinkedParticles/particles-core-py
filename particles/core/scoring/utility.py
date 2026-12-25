# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Usefulness (outcome-learning) utility math for projection ranking.

The ``utility_rules`` layer of §6.4, whose ``rank_score(p) =
effective_confidence(p) + λ · ln(1 + R(p))`` and four normative constraints (a)
through (d) this module implements.

Utility is the *reinforcement* axis of the trust vocabulary, distinct from the
truth axis (§6.3 confidence): it measures how *useful* a belief has proven
to reload, not how likely it is to be *true*. On agent-memory the two are
negatively correlated — a precise dated fact scores high on confidence but is
rarely load-bearing next session, while a soft behavioural guideline scores
lower yet governs behaviour every session.

This module is **pure** (no I/O). It owns two quantities, and the split between
them is the one §6.4 makes normative — store-local *evidence* against portable
*judgment*, the same separation the confidence math observes (§6.3) and the one
given to decay:

- :func:`reinforcement_score` — from the *utility evidence* (per-belief,
  store-local: the ages of the utility events; how they are mined is
  implementation-defined and explicitly not part of the standard), a
  recency-weighted, **channel-weighted** count. Recent, repeated use scores
  high; use that stops fades with ``half_life_uses_days`` — the "deprioritizes
  when it stops being reinforced" mechanic. Two channels feed it: the
  transcript miner (``w = 1``) and the explicit operator gesture,
  which carries more because it fires once where the miner fires
  per session. The gesture's weight is derived from the lift one press should
  buy (:func:`explicit_press_weight`), so re-tuning ``λ`` does not
  change what a press buys.
- :func:`utility_rank_bonus` — from the *utility policy* (per-observer,
  portable: the lens ``utility_rules`` ``rank_lift``, §6.4), an
  **additive** term on the projection *ordering* score. **Promotion-only** by
  construction (``λ ≥ 0``, ``R ≥ 0`` ⇒ bonus ``≥ 0``): lack of use never demotes
  a correct-but-new belief; it only withholds the bonus — §6.4 constraint (b),
  cold-start neutrality.

This supersedes the earlier design (superseded, and
recorded as such in §6.4 constraint (d)): utility was a bounded, saturating
*multiplier* on effective confidence (``clamp(1 + (cap−1)(1−e^{−weight·R}),
floor, cap)``). Measured on a real store, that form failed its own thesis —
``e^{−weight·R}`` saturates at ``R≈6``, so thousands of beliefs pegged the cap
and the head reverted to ordering by base confidence, while the multiplicative
shape gave *less* absolute lift to exactly the low-confidence, high-use
guidelines the lens exists to promote. The additive form fixes both: equal
absolute lift regardless of base confidence, and ``ln(1+R)`` never saturates, so
count magnitude survives monotonically — the sublinear growth §6.4 constraint
(d) requires.

The bonus is added to effective confidence **only on the projection / digest
ranking path** — never the semantic-search retrieval rank (§6.4 constraint (c)),
and never the stored ``confidence.value`` or the read-time
``effective_confidence`` (§6.3). The resulting ``rank_score`` is an *ordering*
score, **not** a probability: it is not confined to ``[0, 1]`` and must not be
presented as a confidence or stored (§6.4 constraint (a)). The resolution of the
policy parameters and the store read of the event ages live in the Engine
(``operations/query/utility_policy.py`` / ``store/utility_store.py``); the math
lives here, in exactly one place.
"""

from __future__ import annotations

import heapq
import math
import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime


def reinforcement_score(
    events: Sequence[tuple[datetime, float]],
    half_life_uses_days: float,
    now: datetime | None = None,
) -> float:
    """Recency-weighted utility evidence: ``Σ wᵢ · 0.5 ** (age_daysᵢ / half_life)``.

    Each utility event contributes a channel weight ``wᵢ`` that decays with its
    age, so a belief reinforced last session counts far more than one reinforced
    a year ago. Returns ``0.0`` for no events — cold-start neutrality, §6.4
    constraint (b).

    **Why the weight is per-event**. The two channels that produce
    evidence have structurally different *rates*, so equal per-event weight does
    not mean equal influence. The transcript miner emits one event per (belief,
    session) and accumulates tens of them unattended; an operator's explicit
    usefulness gesture fires **once**, and is rate-limited to one
    credit per belief per principal per day. At equal weight a deliberate
    gesture would buy ``λ·ln 2`` of rank-lift against the ``λ·ln(1+R)`` a
    well-used belief earns for free — a fraction of head entry — so the explicit
    channel would be unable to move the belief class it exists for. The weight
    is what makes the two channels commensurable.

    The weight is applied here, at read time, rather than stored on the event:
    the half-life already works that way (``R`` is derived from event ages at
    read time), which keeps the channel weight retunable — and
    sweepable by the calibration harness — without rewriting history.

    Args:
        events: ``(observed_at, weight)`` per utility event — when it was
            observed and what its channel is worth. Naive datetimes are treated
            as UTC. Non-positive weights contribute nothing.
        half_life_uses_days: Days for a single event's weight to halve — the
            reinforcement half-life (a lens judgment; §6.4). Must be > 0.
        now: Override for current time (used in tests).
    """
    if half_life_uses_days <= 0 or not events:
        return 0.0
    reference = now if now is not None else datetime.now(UTC)
    total = 0.0
    for ts, weight in events:
        if weight <= 0.0:
            continue
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        age_days = (reference - ts).total_seconds() / 86400.0
        if age_days < 0:
            age_days = 0.0
        total += weight * math.pow(0.5, age_days / half_life_uses_days)
    return total


def utility_rank_bonus(reinforcement: float, lambda_: float) -> float:
    """Additive projection rank-lift: ``λ · ln(1 + R)`` (§6.4).

    The term added to effective confidence to form the projection *ordering*
    score, ``rank_score = effective_confidence + utility_rank_bonus(R, λ)``.

    Monotone and **non-saturating** in ``reinforcement``: a belief used 200×
    still outranks one used 24×, which outranks one used 6× — the count
    magnitude the superseded exponential discarded. Growth is
    logarithmic, so influence is bounded without a hard ceiling: doubling
    reinforcement adds only ``λ·ln 2 ≈ 0.69λ``, so no single popular belief can
    run away with the head — the sublinearity §6.4 constraint (d) requires, and
    the guarantee formerly bought with ``cap``.

    **Promotion-only** (§6.4 constraint (b), preserved): with ``λ ≥ 0`` and
    ``R ≥ 0``
    the result is ``≥ 0``, so utility can only lift a belief's rank, never lower
    it. A belief with no utility evidence (``R = 0``) gets exactly ``+0`` and
    keeps its base position — the cold-start neutrality that makes a store with
    no mined evidence rank byte-for-byte as before. This sign constraint
    subsumes the retired ``floor`` clamp.

    Args:
        reinforcement: The :func:`reinforcement_score` for the belief (≥ 0).
        lambda_: The lens ``rank_lift`` — how far usefulness may reorder the
            projection head (≥ 0; ``0`` disables the lift entirely). A single
            interpretable knob replacing ``weight`` / ``floor`` /
            ``cap`` triple.
    """
    if reinforcement <= 0.0 or lambda_ <= 0.0:
        return 0.0
    return lambda_ * math.log1p(reinforcement)


#: The largest exponent :func:`explicit_press_weight` takes, so the derivation
#: never overflows a float. It binds only below ``λ = L / 700``, where a press
#: then buys ``700·λ`` instead of ``L``.
PRESS_EXPONENT_CAP = 700.0

#: The weight one press carries at a candidate ``λ``, for a sweep that holds the
#: press's lift and moves its weight.
PressWeight = Callable[[float], float]


def explicit_press_weight(target_lift: float, rank_lift: float) -> float:
    """The weight one explicit press carries so that it buys ``target_lift``.

    ``w = e^{L/λ} − 1``, so ``λ·ln(1 + w) = L``: a fresh press on a belief with
    no other use lifts its rank score by exactly ``target_lift`` at the store's
    default ``λ``, whatever that ``λ`` is. A press on a belief that already has
    use ``R`` adds ``λ·ln(1 + R + w) − λ·ln(1 + R)``, less than ``L``.

    Returns ``0.0`` when either argument is non-positive: with the lift off the
    press is an audited event that moves nothing, and ``L = 0`` records presses
    without ranking them. The exponent is clipped at :data:`PRESS_EXPONENT_CAP`.

    Args:
        target_lift: ``utility.explicit_target_lift`` (``L``).
        rank_lift: The store's default ``λ`` (``utility.default.rank_lift``),
            never a lens-resolved one.
    """
    if target_lift <= 0.0 or rank_lift <= 0.0:
        return 0.0
    return math.expm1(min(target_lift / rank_lift, PRESS_EXPONENT_CAP))


# ---------------------------------------------------------------------------
# Calibration sweep
# ---------------------------------------------------------------------------
#
# Auto-fitting ``λ`` was declined — measured on a real store, every
# candidate closed form either overshot the admissible band by 3–8×, returned
# zero (the uncalibrated cap flattens the head's confidence spread to exactly
# 0.0000, so a spread-keyed fit disables the feature it calibrates), or keyed on
# head diversity, which is a proxy for over-extraction rather than for
# utility policy. What ships instead is the *sweep* the operator runs: score the
# grid, report where each named target belief lands and how many head slots hold
# distinct content, and print the resulting admissible band.
#
# The one input a fit cannot manufacture stays with the operator — which beliefs
# *ought* to be in the head. That is a judgment about their own store, and the
# sweep is structured around supplying it rather than inferring it.

_NON_ALNUM_RE = re.compile(r"[^a-z0-9 ]+")
_WS_RE = re.compile(r"\s+")


def content_dedup_key(content: str) -> str:
    """Normalised content key for near-duplicate detection in a rendered head.

    Lowercases, replaces every non-alphanumeric run with a space, and collapses
    whitespace, so two beliefs differing only in punctuation, casing, or
    backtick placement share a key. Deliberately conservative — it matches
    *after* normalisation only, never fuzzily — so a head's distinct-key count
    is an **upper bound** on the genuinely distinct claims it holds, and the
    over-extraction it measures is under- rather than over-reported.
    """
    return _WS_RE.sub(" ", _NON_ALNUM_RE.sub(" ", content.lower())).strip()


def rank_lift_grid(maximum: float, steps: int) -> tuple[float, ...]:
    """The sweep's ``λ`` grid: ``0.0`` plus ``steps`` even values up to ``maximum``.

    ``0.0`` is always included — it is the baseline the whole sweep is read
    against (the pre-utility head — cold-start), and its row is what
    shows that a duplicate pair already sits inside a large head before utility
    touches the ranking at all.

    Args:
        maximum: Largest ``λ`` to evaluate (> 0).
        steps: Number of non-zero grid points (≥ 1). Values are rounded to 6
            decimal places so the report and any JSON round-trip agree.
    """
    if maximum <= 0.0 or steps < 1:
        return (0.0,)
    return (0.0, *(round(maximum * i / steps, 6) for i in range(1, steps + 1)))


@dataclass(frozen=True)
class SweepRow:
    """One belief's inputs to the sweep — the two scored maps, plus its content key.

    Attributes:
        particle_id: The belief's id (also the ranking tiebreaker, matching the
            digest's ``(-score, id)`` order so the sweep ranks what is rendered).
        effective_confidence: The truth-axis score with the utility bonus
            **off** (§6.3) — the base the lift is added to.
        reinforcement: The belief's :func:`reinforcement_score` under its
            resolved half-life.
        content_key: :func:`content_dedup_key` of the belief's content.
        owner_relevant: ``A(p)`` — whether the belief is about the viewer;
            unused by the ``λ`` sweep and consumed by
            :func:`particles.core.scoring.relevance.sweep_owner_rank_lift`,
            which sweeps ``ω`` over these same rows.
        explicit: The belief's decayed count of explicit presses,
            unweighted: ``Σ 0.5^(age/half_life)`` over its explicit events. Its
            weighted share is already in ``reinforcement``.
        explicit_weight: The press weight ``reinforcement`` was computed with,
            so a sweep can re-weight the explicit share at another ``λ``.
    """

    particle_id: str
    effective_confidence: float
    reinforcement: float
    content_key: str
    owner_relevant: bool = False
    explicit: float = 0.0
    explicit_weight: float = 0.0

    def reinforcement_with(self, weight: float) -> float:
        """``R`` with this belief's explicit presses re-weighted to ``weight``."""
        if self.explicit <= 0.0:
            return self.reinforcement
        return max(self.reinforcement + self.explicit * (weight - self.explicit_weight), 0.0)

    def moves(self) -> bool:
        """Whether this belief's lift can change with ``λ``: it has any use or press."""
        return self.reinforcement > 0.0 or self.explicit > 0.0


def _units_at(
    rows: Sequence[SweepRow], lam: float, press_weight: PressWeight | None
) -> dict[str, float]:
    """``ln(1 + R)`` per moving row at ``lam``, re-weighting presses when the lift is held."""
    weight = press_weight(lam) if press_weight is not None else None
    return {
        r.particle_id: math.log1p(
            r.reinforcement_with(weight) if weight is not None else max(r.reinforcement, 0.0)
        )
        for r in rows
    }


@dataclass(frozen=True)
class HeadOutcome:
    """What one ``λ`` does to one surface's rendered head of ``head_size`` beliefs.

    Attributes:
        head_size: The surface's rendered ``N`` — a per-surface
            config knob, *not* a store property, which is why the band has to be
            reported per surface rather than once.
        distinct_contents: Distinct :func:`content_dedup_key` values in the head.
        largest_duplicate_cluster: Size of the biggest same-key group in the
            head — 1 when every slot is distinct.
        required_distinct: The distinct count this head must reach to pass.
        target_ranks: ``(particle_id, rank)`` pairs for the operator's named
            target beliefs, ranked over the whole population (1-based). A target
            absent from the scored set is reported as rank ``0``.
    """

    head_size: int
    distinct_contents: int
    largest_duplicate_cluster: int
    required_distinct: int
    target_ranks: tuple[tuple[str, int], ...]

    @property
    def targets_in_head(self) -> bool:
        """Every named target ranks inside this head (vacuously true with none)."""
        return all(0 < rank <= self.head_size for _pid, rank in self.target_ranks)

    @property
    def diverse(self) -> bool:
        """The head holds at least ``required_distinct`` distinct contents."""
        return self.distinct_contents >= self.required_distinct

    @property
    def admissible(self) -> bool:
        """Both acceptance criteria hold for this surface at this ``λ``."""
        return self.targets_in_head and self.diverse


@dataclass(frozen=True)
class SweepPoint:
    """One grid point: the outcome at this ``λ`` for every requested head size."""

    rank_lift: float
    heads: tuple[HeadOutcome, ...]


@dataclass(frozen=True)
class RankLiftBand:
    """The admissible ``λ`` interval, as resolved by the grid.

    ``low``/``high`` are grid points, so the true edges lie within one grid step.
    ``contiguous`` is False when some interior grid point fails — a shape worth
    seeing rather than smoothing over, since the acceptance objective is **not
    monotone** in ``λ`` — a target's rank improves, then worsens
    again as duplicate clusters overtake it.
    """

    low: float | None
    high: float | None
    contiguous: bool

    @property
    def empty(self) -> bool:
        """No grid point satisfied both criteria for this surface."""
        return self.low is None

    def contains(self, value: float) -> bool:
        """``value`` lies within the band's closed interval."""
        if self.low is None or self.high is None:
            return False
        return self.low <= value <= self.high


@dataclass(frozen=True)
class RankLiftSweep:
    """The whole sweep: every grid point, the per-surface bands, and their overlap.

    Attributes:
        points: One :class:`SweepPoint` per grid ``λ``, in grid order.
        bands: ``(head_size, band)`` per swept surface, in the order requested.
        intersection: The band of ``λ`` values admissible for **every** surface.
            Empty when the surfaces cannot be satisfied at once — a real
            property of the store, not a failure of the sweep.
        configured_rank_lift: The store's configured ``λ``, for the in/out-of-band
            flag. ``None`` when the caller did not supply it.
        scored: How many beliefs were scored.
    """

    points: tuple[SweepPoint, ...]
    bands: tuple[tuple[int, RankLiftBand], ...]
    intersection: RankLiftBand
    configured_rank_lift: float | None
    scored: int

    @property
    def configured_admissible(self) -> bool:
        """The configured ``λ`` sits inside the all-surface intersection."""
        return self.configured_rank_lift is not None and self.intersection.contains(
            self.configured_rank_lift
        )


def _band(grid: Sequence[float], admissible: Sequence[bool]) -> RankLiftBand:
    """Reduce a per-grid-point admissibility mask to its interval + contiguity."""
    hits = [lam for lam, ok in zip(grid, admissible, strict=True) if ok]
    if not hits:
        return RankLiftBand(low=None, high=None, contiguous=True)
    low, high = min(hits), max(hits)
    interior = [ok for lam, ok in zip(grid, admissible, strict=True) if low <= lam <= high]
    return RankLiftBand(low=low, high=high, contiguous=all(interior))


def sweep_rank_lift(
    rows: Sequence[SweepRow],
    *,
    grid: Sequence[float],
    head_sizes: Sequence[int],
    target_ids: Sequence[str] = (),
    distinct_ratio: float = 0.95,
    configured_rank_lift: float | None = None,
    press_weight: PressWeight | None = None,
) -> RankLiftSweep:
    """Rank the store at every ``λ`` on the grid and reduce to per-surface bands.

    Pure and store-free: the caller supplies the two scored maps (the
    "two-map recipe") as :class:`SweepRow` values, and this ranks them
    by ``effective_confidence + λ·ln(1 + R)`` with the digest's ``(-score, id)``
    tiebreak — the same ordering key the projection and digest render, so the
    sweep measures the rendered artifact rather than a proxy for it.

    Args:
        rows: One entry per scored belief.
        grid: The ``λ`` values to evaluate (see :func:`rank_lift_grid`).
        head_sizes: Each surface's rendered ``N``. Sizes larger than the
            population are evaluated against the whole population.
        target_ids: Beliefs the operator asserts *ought* to reach the head — the
            label a fit cannot manufacture. With none supplied,
            only the diversity criterion constrains the band.
        distinct_ratio: Fraction of head slots that must hold distinct content.
            Defaults to ``0.95`` rather than ``1.0`` because a strict
            all-distinct criterion is unsatisfiable at large ``N`` on a store
            with any over-extraction at all — on the dogfood store a duplicate
            pair sits inside the top-120 at ``λ = 0``.
        configured_rank_lift: The store's configured ``λ``, carried through for
            the in/out-of-band flag.
        press_weight: The weight one press carries at a candidate ``λ``, when
            the store holds presses at a target lift. ``None``
            keeps every belief's ``R`` as loaded (a pinned weight).

    Returns:
        A :class:`RankLiftSweep`. With no rows, every band is empty.
    """
    sizes = tuple(dict.fromkeys(int(n) for n in head_sizes if n > 0))
    if not rows or not sizes:
        return RankLiftSweep(
            points=(),
            bands=tuple((n, RankLiftBand(None, None, True)) for n in sizes),
            intersection=RankLiftBand(None, None, True),
            configured_rank_lift=configured_rank_lift,
            scored=len(rows),
        )

    wanted = tuple(dict.fromkeys(target_ids))
    fixed_unit = _units_at(rows, 0.0, None)
    pressed = [r for r in rows if r.explicit > 0.0]
    points: list[SweepPoint] = []

    for lam in grid:
        bonus_unit = (
            {**fixed_unit, **_units_at(pressed, lam, press_weight)}
            if press_weight is not None and pressed
            else fixed_unit
        )
        ordered = sorted(
            rows,
            key=lambda r: (
                -(r.effective_confidence + lam * bonus_unit[r.particle_id]),
                r.particle_id,
            ),
        )
        position = {r.particle_id: i + 1 for i, r in enumerate(ordered)}
        target_ranks = tuple((pid, position.get(pid, 0)) for pid in wanted)
        heads: list[HeadOutcome] = []
        for n in sizes:
            keys = Counter(r.content_key for r in ordered[:n])
            effective_n = min(n, len(ordered))
            heads.append(
                HeadOutcome(
                    head_size=n,
                    distinct_contents=len(keys),
                    largest_duplicate_cluster=max(keys.values()),
                    required_distinct=math.ceil(effective_n * distinct_ratio),
                    target_ranks=target_ranks,
                )
            )
        points.append(SweepPoint(rank_lift=lam, heads=tuple(heads)))

    bands = tuple(
        (n, _band(list(grid), [p.heads[i].admissible for p in points])) for i, n in enumerate(sizes)
    )
    intersection = _band(
        list(grid),
        [all(h.admissible for h in p.heads) for p in points],
    )
    return RankLiftSweep(
        points=tuple(points),
        bands=bands,
        intersection=intersection,
        configured_rank_lift=configured_rank_lift,
        scored=len(rows),
    )


# ---------------------------------------------------------------------------
# The rank-lift monitor
# ---------------------------------------------------------------------------
#
# The sweep above needs an operator to name its targets, so nothing runs it
# unattended. The monitor checks the thesis the targets stood for instead:
# beliefs the agent keeps applying *outside* the head reach the head (the floor),
# and the head keeps room for beliefs that have not earned use yet (the ceiling,
# the exposure loop). Which beliefs form that cohort is an Engine read
# (utility events against the start-context record); everything below
# is pure, and it judges a static scalar without contributing to any rank, so
# the locality invariant does not apply to it.

#: The cohort size for the retention figure: the top beliefs by total ``R``,
#: reported beside the verdict and never part of it.
RETENTION_COHORT = 10

#: Verdicts that are out of band, the ones a transition alert can be raised on.
OUT_OF_BAND: frozenset[str] = frozenset({"below_floor", "above_ceiling", "no_band"})


@dataclass(frozen=True)
class MonitorThresholds:
    """The monitor's three report thresholds (``utility.monitor``)."""

    capture: float = 0.75
    min_cohort: int = 3
    entry_share: float = 0.25


class LiftRanker:
    """Ranks one view at any ``λ`` with the digest's ``(-score, id)`` order, cheaply.

    Only beliefs with ``R > 0`` move as ``λ`` changes; the rest keep one fixed
    order. Sorting the moving set per ``λ`` and merging it with the fixed one is
    the same ordering :func:`sweep_rank_lift` produces, at a cost proportional to
    the moving set (finding 8).
    """

    def __init__(self, rows: Sequence[SweepRow], press_weight: PressWeight | None = None) -> None:
        self._fixed = sorted(
            (r for r in rows if not r.moves()),
            key=lambda r: (-r.effective_confidence, r.particle_id),
        )
        self._moving = [r for r in rows if r.moves()]
        self._unit = _units_at(self._moving, 0.0, None)
        # A pressed belief's R depends on λ when the press's lift is held.
        self._press_weight = press_weight
        self._pressed = [r for r in self._moving if r.explicit > 0.0]

    def _scored(self, lam: float) -> list[tuple[float, str, SweepRow]]:
        unit = self._unit
        if self._press_weight is not None and self._pressed:
            unit = {**unit, **_units_at(self._pressed, lam, self._press_weight)}
        moving = [
            (-(r.effective_confidence + lam * unit[r.particle_id]), r.particle_id, r)
            for r in self._moving
        ]
        moving.sort(key=lambda t: (t[0], t[1]))
        return moving

    def ordered(self, lam: float, limit: int | None = None) -> list[SweepRow]:
        """The view's beliefs in rendered order at ``lam``; at most ``limit`` of them."""
        fixed = ((-r.effective_confidence, r.particle_id, r) for r in self._fixed)
        out: list[SweepRow] = []
        for _score, _pid, row in heapq.merge(self._scored(lam), fixed, key=lambda t: (t[0], t[1])):
            out.append(row)
            if limit is not None and len(out) >= limit:
                break
        return out


#: The id a hypothetical probe ranks under. It sorts after every real id, so a
#: probe loses every tie and its rank is never flattered.
PROBE_ID = "\U0010ffff"


class PressSimulator:
    """Where one fresh press would put a belief, at any ``λ``.

    Pure and read-only: nothing is written, and a press is simulated by adding
    its weight to the belief's ``R`` (a fresh press has not decayed). Ranks use
    the digest's ``(-score, id)`` order. With ``owner_lift`` (``ω``) the owner
    view is ranked, a viewer belief carrying ``ω`` on top.

    Beliefs with no use and no press keep one score at every ``λ``, so they are
    sorted once and counted by bisection; only the moving set is scored per
    ``λ``, as :class:`LiftRanker` does. Each press is simulated alone: the other
    beliefs stay at their loaded ``R``.
    """

    def __init__(
        self,
        rows: Sequence[SweepRow],
        *,
        owner_lift: float = 0.0,
        press_weight: PressWeight | None = None,
    ) -> None:
        self._owner_lift = owner_lift
        self._press_weight = press_weight
        self._rows = {r.particle_id: r for r in rows}
        self._fixed_key = {
            r.particle_id: (-self._base(r), r.particle_id) for r in rows if not r.moves()
        }
        self._fixed_keys = sorted(self._fixed_key.values())
        self._moving = [r for r in rows if r.moves()]

    def _base(self, row: SweepRow) -> float:
        return row.effective_confidence + (self._owner_lift if row.owner_relevant else 0.0)

    def _reinforcement(self, row: SweepRow, lam: float) -> float:
        if self._press_weight is None:
            return max(row.reinforcement, 0.0)
        return row.reinforcement_with(self._press_weight(lam))

    def _rank(self, key: tuple[float, str], lam: float, exclude: str | None = None) -> int:
        ahead = bisect_left(self._fixed_keys, key)
        own = self._fixed_key.get(exclude) if exclude is not None else None
        if own is not None and own < key:
            ahead -= 1
        for r in self._moving:
            if r.particle_id == exclude:
                continue
            score = self._base(r) + lam * math.log1p(self._reinforcement(r, lam))
            if (-score, r.particle_id) < key:
                ahead += 1
        return ahead + 1

    def rank_after_press(self, particle_id: str, lam: float, weight: float) -> int:
        """The 1-based rank ``particle_id`` takes after one press of ``weight``; 0 if absent."""
        row = self._rows.get(particle_id)
        if row is None:
            return 0
        pressed = self._reinforcement(row, lam) + max(weight, 0.0)
        score = self._base(row) + lam * math.log1p(pressed)
        return self._rank((-score, particle_id), lam, exclude=particle_id)

    def probe_rank(
        self,
        effective_confidence: float,
        lam: float,
        weight: float,
        *,
        owner_relevant: bool = False,
    ) -> int:
        """The rank one press would give a belief with no use at ``effective_confidence``."""
        base = effective_confidence + (self._owner_lift if owner_relevant else 0.0)
        score = base + lam * math.log1p(max(weight, 0.0))
        return self._rank((-score, PROBE_ID), lam)


@dataclass(frozen=True)
class MonitorHead:
    """The monitor's reading of one rendered head of ``head_size`` beliefs in one view.

    Attributes:
        head_size: The surface's ``N``.
        verdict: ``in_band`` | ``below_floor`` | ``above_ceiling`` | ``no_band`` |
            ``cold``. ``cold`` carries no judgement (the cohort is too small).
        cohort_size: Cohort beliefs in this view.
        captured: Cohort beliefs inside the head at the configured ``λ``.
        entry_share: Share of head slots held by beliefs with ``R = 0`` at the
            configured ``λ``.
        floor: The grid band where the capture criterion holds.
        ceiling: The grid band where the entry-share criterion holds.
        band: The grid band where both hold.
        retained: Of the top :data:`RETENTION_COHORT` beliefs by total ``R``, how
            many the head holds at the configured ``λ``. Reported, never judged:
            most of that credit was earned through the head itself.
        retention_size: How many beliefs that retention cohort has.
        distinct_contents: Distinct content keys in the head at the configured
            ``λ`` (the diversity figure, a duplicate-mass signal).
    """

    head_size: int
    verdict: str
    cohort_size: int
    captured: int
    entry_share: float
    floor: RankLiftBand
    ceiling: RankLiftBand
    band: RankLiftBand
    retained: int
    retention_size: int
    distinct_contents: int


def evaluate_rank_lift_monitor(
    rows: Sequence[SweepRow],
    *,
    cohort_ids: Collection[str],
    grid: Sequence[float],
    head_sizes: Sequence[int],
    configured_rank_lift: float,
    thresholds: MonitorThresholds,
    press_weight: PressWeight | None = None,
) -> tuple[MonitorHead, ...]:
    """Judge the configured ``λ`` for one view at each head size (§3).

    Pure. ``rows`` are the view's beliefs; ``cohort_ids`` the off-head cohort the
    Engine selected (ids outside ``rows`` are ignored, so one store-wide cohort
    serves every view). Every grid point is evaluated and each criterion is
    reduced to a band the way :func:`sweep_rank_lift` reduces its own, with
    contiguity reported rather than assumed. The verdict reads the configured
    value itself, not the nearest grid point. ``press_weight`` holds presses at
    their target lift across the grid.
    """
    sizes = tuple(dict.fromkeys(int(n) for n in head_sizes if n > 0))
    present = {r.particle_id for r in rows}
    cohort = frozenset(pid for pid in cohort_ids if pid in present)
    retention = frozenset(
        r.particle_id
        for r in sorted(
            (r for r in rows if r.reinforcement > 0.0),
            key=lambda r: (-r.reinforcement, r.particle_id),
        )[:RETENTION_COHORT]
    )
    ranker = LiftRanker(rows, press_weight)
    widest = max(sizes, default=0)

    def reading(lam: float) -> list[SweepRow]:
        return ranker.ordered(lam, widest)

    per_grid = [reading(lam) for lam in grid]
    at_configured = reading(configured_rank_lift)
    heads: list[MonitorHead] = []
    for n in sizes:
        effective_n = min(n, len(rows))

        def capture_ok(head: Sequence[SweepRow]) -> bool:
            held = sum(1 for r in head if r.particle_id in cohort)
            return bool(cohort) and held >= thresholds.capture * len(cohort) - 1e-12

        def entry_ok(head: Sequence[SweepRow], size: int = effective_n) -> bool:
            if size == 0:
                return True
            return sum(1 for r in head if r.reinforcement <= 0.0) >= (
                thresholds.entry_share * size - 1e-12
            )

        floor_mask = [capture_ok(h[:n]) for h in per_grid]
        ceiling_mask = [entry_ok(h[:n]) for h in per_grid]
        floor = _band(list(grid), floor_mask)
        ceiling = _band(list(grid), ceiling_mask)
        band = _band(list(grid), [a and b for a, b in zip(floor_mask, ceiling_mask, strict=True)])

        head = at_configured[:n]
        captured = sum(1 for r in head if r.particle_id in cohort)
        empty_slots = sum(1 for r in head if r.reinforcement <= 0.0)
        share = empty_slots / effective_n if effective_n else 1.0
        if len(cohort) < thresholds.min_cohort:
            verdict = "cold"
        elif capture_ok(head) and entry_ok(head):
            verdict = "in_band"
        elif band.empty:
            verdict = "no_band"
        elif not capture_ok(head):
            verdict = "below_floor"
        else:
            verdict = "above_ceiling"
        heads.append(
            MonitorHead(
                head_size=n,
                verdict=verdict,
                cohort_size=len(cohort),
                captured=captured,
                entry_share=round(share, 4),
                floor=floor,
                ceiling=ceiling,
                band=band,
                retained=sum(1 for r in head if r.particle_id in retention),
                retention_size=len(retention),
                distinct_contents=len({r.content_key for r in head}),
            )
        )
    return tuple(heads)


def plan_alert(
    current: Mapping[str, str],
    previous: Mapping[str, str] | None,
    previous_alert: str | None,
    new_alert: str,
) -> str | None:
    """Whether this run raises, carries or clears the monitor's alert.

    ``current`` and ``previous`` map a reading (one view at one head size) to its
    verdict. An alert is new only when some reading moves to an out-of-band
    verdict it did not have last run; it is carried while any reading stays out
    of band; and it clears when none is. With no previous run to compare against
    (the first run after activation) nothing is raised: a standing verdict known
    at activation is in the activation report, and a card about it would be one
    nobody can act on yet.
    """
    if previous is None:
        return None
    if any(v in OUT_OF_BAND and previous.get(k) != v for k, v in current.items()):
        return new_alert
    if previous_alert is not None and any(v in OUT_OF_BAND for v in current.values()):
        return previous_alert
    return None


def target_transitions(
    current: Mapping[str, Collection[int]],
    previous: Mapping[str, Collection[int]] | None,
    head_sizes: Collection[int],
) -> list[tuple[str, int, str]]:
    """Named targets that entered or left a head since the last run.

    ``current`` / ``previous`` map a target id to the head sizes it sits inside.
    Returns ``(target, head_size, "entered" | "left")`` in target, then head
    order. A target the previous run did not report is compared against nothing
    and yields no transition.
    """
    if previous is None:
        return []
    out: list[tuple[str, int, str]] = []
    for pid in sorted(current):
        if pid not in previous:
            continue
        now, then = set(current[pid]), set(previous[pid])
        for n in sorted(head_sizes):
            if n in now and n not in then:
                out.append((pid, n, "entered"))
            elif n in then and n not in now:
                out.append((pid, n, "left"))
    return out
