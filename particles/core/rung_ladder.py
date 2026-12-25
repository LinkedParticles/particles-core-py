# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The rung ladder: the cheapest reasoner that can make progress answers first.

The engine asks a few yes-or-no questions about a pair of claims or about one
candidate: is this pair a contradiction, does this update fill that slot, are
these one claim, is this candidate entailed by its premises. Each is a
**question kind**, and each kind has one **ladder** of **rungs** that can
answer it. This module is the pure half of that protocol:

* a per-kind verdict vocabulary that always contains ``ABSTAIN``
  (:class:`ContradictionVerdict`, :class:`UpdateVerdict`,
  :class:`DuplicateVerdict`, :class:`CandidateVerdict`, the per-claim
  :class:`EpisodeVerdict`, and :class:`ToldVerdict`);
* :class:`Rung`: ``applies``, ``decide``, an ordinal :class:`CostClass`, and a
  name-plus-version :class:`RungStamp`;
* **confirmation rungs**, which run only on a named provisional verdict of a
  cheaper rung and replace it;
* **shadow rungs**, whose verdict is recorded and never returned;
* :class:`Ladder` and its stepper :class:`LadderRun`: rungs in ascending cost
  class, the first verdict that is not ``ABSTAIN`` wins, stamped with its
  rung; ``ABSTAIN`` with no rung named when every rung abstains;
* :class:`Bar` and :func:`read_bar`: the admission bar a rung's labelled
  verdicts are read against, a truncated sequential probability ratio test
  whose reading is admit, keep watching or reject, and which may be read after
  every label. :data:`WRITE_BAR` and :data:`WITHHOLD_BAR` are the
  two compiled-in bars.

A rung that needs I/O (a store lookup, a fetch, a completion) is declared
here with ``decide=None`` and bound in the shell to an injected callable: the
shell asks :meth:`LadderRun.next_rung` which rung to run, runs it, and hands
the verdict back with :meth:`LadderRun.record`. The decision of which rung
runs, and which verdict stands, never leaves this module (D2). A
ladder whose rungs are all pure is settled in one call by :func:`settle`.

Availability is the shell's to report, rung by rung: a ``network`` rung is
unavailable when the egress policy refuses its endpoint, a
``model`` rung while the completion circuit breaker is open. An
unavailable rung abstains; it never fails the ladder.

Pure: no I/O, no logging.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Generic, TypeVar

__all__ = [
    "BARS",
    "WITHHOLD_BAR",
    "WRITE_BAR",
    "Availability",
    "Bar",
    "BarOutcome",
    "BarReading",
    "ContradictionVerdict",
    "CostClass",
    "DuplicateVerdict",
    "CandidateVerdict",
    "EpisodeVerdict",
    "Ladder",
    "LadderRun",
    "QuestionKind",
    "Rung",
    "RungStamp",
    "Settled",
    "StatedVerdict",
    "SubjectVerdict",
    "ToldVerdict",
    "UpdateVerdict",
    "annotation_is_current",
    "bar_named",
    "read_bar",
    "settle",
    "stamp_guarded",
]


class QuestionKind(StrEnum):
    """Which question a ladder answers. One ladder per kind."""

    CONTRADICTION = "contradiction"
    """Can both claims of a pair be true at once?"""
    UPDATE = "update"
    """Does the later claim give the earlier one's slot a new value?"""
    DUPLICATE = "duplicate"
    """Are the two claims one claim?"""
    ENTAILMENT = "entailment"
    """Is a candidate entailed by the conjunction of its premises?"""
    EPISODE = "episode"
    """Is one transcript claim true only of the moment its session reports?

    The one per-claim question: its verdict chooses how the pair
    questions are put to the owner and is a premise of no other question."""
    SUBJECT_IDENTITY = "subject_identity"
    """Are a stranded subject and a main-body subject one entity?"""
    SUBJECT_MENTION = "subject_mention"
    """Does a belief on a stranded subject name a main-body subject it does not link?

    Neither stitch verdict is a premise of the other."""
    TOLD = "told"
    """Does a session's candidate claim add nothing to a passage it was told?

    Asked of (candidate, told sentence), directional. A ``TOLD``
    verdict marks the candidate and keys it by its teller; it never withholds
    it, and it is a premise of no other question."""
    STATED = "stated"
    """Does a source's text still state a claim?

    Asked of (claim, text), directional. A ``STATED`` verdict
    keeps a claim the generation cascade would retire; it is a premise of no
    other question."""


class ContradictionVerdict(StrEnum):
    """The contradiction ladder's vocabulary."""

    YES = "yes"
    NO = "no"
    ABSTAIN = "abstain"


class UpdateVerdict(StrEnum):
    """The update ladder's vocabulary: the four-way slot verdict plus ``ABSTAIN``.

    The first three mirror :class:`particles.core.conflict_resolution.SlotVerdict`
    value for value, so the port keeps ``FIXED`` apart from ``DIFFERENT``.
    ``ABSTAIN`` is the old "no verdict", which every caller reads as keep.
    """

    DIFFERENT = "different"
    CHANGES = "changes"
    FIXED = "fixed"
    ABSTAIN = "abstain"


class DuplicateVerdict(StrEnum):
    """The duplicate ladder's vocabulary."""

    SAME = "same"
    DIFFERENT = "different"
    ABSTAIN = "abstain"


class CandidateVerdict(StrEnum):
    """The candidate ladder's vocabulary: the abstraction gate."""

    ENTAILED = "entailed"
    NOT_ENTAILED = "not_entailed"
    ABSTAIN = "abstain"


class EpisodeVerdict(StrEnum):
    """The episode ladder's vocabulary."""

    SESSION_BOUND = "session_bound"
    """The claim reports its session's moment: a state then, or an act performed in it."""
    STANDING = "standing"
    """The claim holds beyond the session, or records history a reader would ask for."""
    ABSTAIN = "abstain"


class SubjectVerdict(StrEnum):
    """The two stitch ladders' vocabulary."""

    YES = "yes"
    NO = "no"
    ABSTAIN = "abstain"


class ToldVerdict(StrEnum):
    """The told ladder's vocabulary."""

    TOLD = "told"
    """The candidate adds nothing to the told sentence."""
    NOT_TOLD = "not_told"
    """The candidate says something the sentence does not. No rung returns it yet."""
    ABSTAIN = "abstain"


class StatedVerdict(StrEnum):
    """The stated ladder's vocabulary."""

    STATED = "stated"
    """The text states the claim."""
    NOT_STATED = "not_stated"
    """The text does not state the claim. No rung returns it yet: a missing
    anchor does not show the text dropped the claim."""
    ABSTAIN = "abstain"


class CostClass(IntEnum):
    """What a rung touches, as an ordinal: the order is stable across machines.

    Dollar cost is a property of the provider a model rung resolves to and
    lives in ``config.llm``; a ladder never learns a price.
    """

    PURE = 0
    """Only the input's own fields."""
    LOCAL = 1
    """One store lookup or a cached index."""
    NETWORK = 2
    """A fetch the egress policy may refuse."""
    MODEL = 3
    """A completion, behind the circuit breaker."""


class BarOutcome(StrEnum):
    """What a bar's reading says about a rung's labelled verdicts."""

    ADMIT = "admit"
    """The rung may short-circuit its ladder; the owner records the admission."""
    KEEP_WATCHING = "keep watching"
    """Labels keep accruing; neither boundary is crossed."""
    REJECT = "reject"
    """This version of the rung is not admitted on this bar; only the owner reopens it."""


@dataclass(frozen=True)
class Bar:
    """An admission bar: a truncated sequential probability ratio test.

    The test is Wald's, for a Bernoulli precision: the floor against the
    target. Each correct label adds ``ln(target / floor)`` to the
    log-likelihood ratio and each wrong one ``ln((1 - target) / (1 - floor))``.
    The rung is admitted when the ratio reaches ``ln((1 - beta) / alpha)`` and
    rejected when it falls to ``ln(beta / (1 - alpha))``, or when ``cap``
    labels leave it between the two. Its error rates hold however often it is
    read, which a running proportion watched until it passes does not.

    A changed setting is a new bar under a new name, never an edit: a standing
    is always read against the version it was declared with.
    """

    name: str
    """``write@1``, ``withhold@1``: the name a record cites."""
    floor: float
    """A rung this precise or worse must not be admitted."""
    target: float
    """A rung this precise should be admitted."""
    alpha: float
    """The chance of admitting a rung at the floor."""
    beta: float
    """The chance of rejecting a rung at the target."""
    cap: int
    """Labels after which a rung still undecided is rejected."""

    def __post_init__(self) -> None:
        if not 0.0 < self.floor < self.target < 1.0:
            raise ValueError(f"bar {self.name}: needs 0 < floor < target < 1")
        if not (0.0 < self.alpha < 0.5 and 0.0 < self.beta < 0.5):
            raise ValueError(f"bar {self.name}: alpha and beta lie in (0, 0.5)")
        if self.cap < 1:
            raise ValueError(f"bar {self.name}: the cap is at least one label")

    @property
    def upper(self) -> float:
        """The log-likelihood ratio at which the rung is admitted."""
        return math.log((1 - self.beta) / self.alpha)

    @property
    def lower(self) -> float:
        """The log-likelihood ratio at which the rung is rejected."""
        return math.log(self.beta / (1 - self.alpha))

    @property
    def step_correct(self) -> float:
        """What one correct label adds."""
        return math.log(self.target / self.floor)

    @property
    def step_wrong(self) -> float:
        """What one wrong label adds (negative)."""
        return math.log((1 - self.target) / (1 - self.floor))

    def llr(self, correct: int, labelled: int) -> float:
        """The log-likelihood ratio of ``correct`` right labels out of ``labelled``."""
        return correct * self.step_correct + (labelled - correct) * self.step_wrong


@dataclass(frozen=True)
class BarReading:
    """One reading of a bar on one tally."""

    bar: Bar
    outcome: BarOutcome
    correct: int
    labelled: int
    llr: float
    to_admit: int | None
    """Further correct labels in a row that would admit; ``0`` once admitted,
    ``None`` once rejected or when the cap comes first."""


def read_bar(bar: Bar, correct: int, labelled: int) -> BarReading:
    """Read ``bar`` on ``correct`` right labels out of ``labelled``.

    Pure, and safe to call after every label. At the cap, a rung neither
    boundary has decided is rejected. Raises ``ValueError`` on an impossible
    tally.
    """
    if labelled < 0 or not 0 <= correct <= labelled:
        raise ValueError(f"not a tally: {correct} correct of {labelled}")
    value = bar.llr(correct, labelled)
    if value >= bar.upper:
        return BarReading(bar, BarOutcome.ADMIT, correct, labelled, value, 0)
    if value <= bar.lower or labelled >= bar.cap:
        return BarReading(bar, BarOutcome.REJECT, correct, labelled, value, None)
    # The 1e-12 absorbs rounding when the gap is an exact multiple of a step.
    needed = max(1, math.ceil((bar.upper - value) / bar.step_correct - 1e-12))
    to_admit = needed if labelled + needed <= bar.cap else None
    return BarReading(bar, BarOutcome.KEEP_WATCHING, correct, labelled, value, to_admit)


#: For a verdict that retires, merges, links or otherwise writes without a
#: gesture. Admits a perfect rung after 87 straight correct labels.
WRITE_BAR = Bar("write@1", floor=0.95, target=0.99, alpha=0.025, beta=0.10, cap=400)

#: For a verdict that only withholds a card and writes nothing.
#: Admits a perfect rung after 43 straight correct labels.
WITHHOLD_BAR = Bar("withhold@1", floor=0.90, target=0.98, alpha=0.025, beta=0.10, cap=200)

#: Every compiled-in bar, by name.
BARS: dict[str, Bar] = {bar.name: bar for bar in (WRITE_BAR, WITHHOLD_BAR)}


def bar_named(name: str) -> Bar:
    """The compiled-in bar called ``name``. Raises ``KeyError`` for an unknown one."""
    return BARS[name]


@dataclass(frozen=True, order=True)
class RungStamp:
    """Which reasoner, at which version, produced a verdict (the discipline)."""

    name: str
    version: str

    def __str__(self) -> str:
        return f"{self.name}@{self.version}"

    @classmethod
    def parse(cls, text: str) -> RungStamp:
        """The stamp :meth:`__str__` rendered. Raises ``ValueError`` on another shape."""
        name, sep, version = text.rpartition("@")
        if not sep or not name or not version:
            raise ValueError(f"not a rung stamp: {text!r}")
        return cls(name, version)


I = TypeVar("I")  # noqa: E741 - the conventional name for a ladder's input type
V = TypeVar("V", bound=StrEnum)


def _always(_: object) -> bool:
    return True


@dataclass(frozen=True)
class Rung(Generic[I, V]):
    """One reasoner on one ladder.

    ``decide`` is ``None`` for a rung that needs I/O; the shell binds it. A
    pure or local rung declared with ``decide`` can be settled here.
    """

    name: str
    version: str
    cost: CostClass
    decide: Callable[[I], V] | None = None
    """The verdict on one input. Abstention is always permitted and always free."""
    applies: Callable[[I], bool] = _always
    """Whether this rung can see this input at all; ``False`` reads as abstain."""
    confirms: frozenset[str] = frozenset()
    """Non-empty for a **confirmation rung**: the provisional verdicts (values)
    of a cheaper rung it runs on. Its verdict, ``ABSTAIN`` included, replaces
    the provisional one, and it never runs without one."""
    shadow: bool = False
    """A rung that has not met its bar: its verdict is recorded
    and never returned. A ``model`` rung is never shadow."""
    endpoint: tuple[str, int | None] | None = None
    """A ``network`` rung's destination, which the egress policy is asked about."""
    content_keyed: bool = True
    """The verdict is a function of the two claim texts and the rung's version,
    so the probe ledger may key it on their content hashes. ``False`` for a
    rung that reads a per-record field (the stored modality), whose verdict two
    records with one text need not share."""
    bar: Bar | None = None
    """The admission bar its owner-labelled verdicts are read against.
    Required of a shadow rung; on an admitted rung, the bar its admission
    was or would be read on; ``None`` for a rung admitted by argument."""

    def __post_init__(self) -> None:
        if self.shadow and self.cost is CostClass.MODEL:
            raise ValueError(f"rung {self.name}: a model rung is never run in shadow")
        if self.shadow and self.confirms:
            raise ValueError(f"rung {self.name}: a confirmation rung cannot be shadow")
        if self.cost is CostClass.NETWORK and self.endpoint is None:
            raise ValueError(f"rung {self.name}: a network rung names its endpoint")
        if self.shadow and self.bar is None:
            raise ValueError(f"rung {self.name}: a shadow rung names the bar it is watched on")

    @property
    def stamp(self) -> RungStamp:
        """The stamp every verdict of this rung carries."""
        return RungStamp(self.name, self.version)

    @property
    def confirming(self) -> bool:
        """True for a confirmation rung."""
        return bool(self.confirms)


def _allow_all(_host: str, _port: int | None) -> bool:
    return True


@dataclass(frozen=True)
class Availability:
    """What the shell reports about the world before each rung runs.

    The default is everything available, which is what a test or an all-pure
    ladder wants.
    """

    egress_allows: Callable[[str, int | None], bool] = _allow_all
    """The no-egress setting's verdict on a destination."""
    breaker_open: bool = False
    """The completion circuit breaker is tripped."""

    def admits(self, rung: Rung[I, V]) -> bool:
        """Whether ``rung`` may run at all under this availability."""
        if rung.cost is CostClass.NETWORK:
            assert rung.endpoint is not None  # checked at construction
            return self.egress_allows(*rung.endpoint)
        if rung.cost is CostClass.MODEL:
            return not self.breaker_open
        return True


@dataclass(frozen=True)
class Settled(Generic[V]):
    """A ladder's answer, and what every rung that ran said."""

    verdict: V
    decided_by: RungStamp | None
    """The rung whose verdict stands; ``None`` when every rung abstained."""
    trail: tuple[tuple[RungStamp, V], ...] = ()
    """Every non-shadow rung that ran, with its verdict, in run order."""
    shadow: tuple[tuple[RungStamp, V], ...] = ()
    """Every shadow rung that ran, with its verdict. Never returned."""


@dataclass(frozen=True)
class Ladder(Generic[I, V]):
    """The rungs that answer one question kind, in ascending cost class.

    The order within a class is the declaration order: a rung's docstring
    records the measured median wall time that placed it.
    The order is fixed and declared, never a market.
    """

    kind: QuestionKind
    abstain: V
    rungs: tuple[Rung[I, V], ...]

    def __post_init__(self) -> None:
        names = [r.name for r in self.rungs]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.kind} ladder: rung names repeat: {names}")
        for rung in self.rungs:
            if self.abstain.value in rung.confirms:
                raise ValueError(f"rung {rung.name}: a confirmation rung never runs on ABSTAIN")
        ordered = tuple(sorted(self.rungs, key=lambda r: r.cost))
        # A confirmation rung runs only on a provisional verdict, and the
        # stepper never revisits a rung it has passed, so a confirmer sorted
        # before a rung that could produce its verdict would be skipped
        # forever with no error. Every confirmation rung must therefore sort
        # after every rung that is not one.
        confirming_seen: Rung[I, V] | None = None
        for rung in ordered:
            if rung.confirming:
                confirming_seen = rung
            elif confirming_seen is not None:
                raise ValueError(
                    f"rung {confirming_seen.name}: a confirmation rung sorts after every "
                    f"non-confirming rung, but {rung.name} ({rung.cost.name.lower()}) follows it"
                )
        object.__setattr__(self, "rungs", ordered)

    def rung(self, name: str) -> Rung[I, V]:
        """The rung called ``name``."""
        for rung in self.rungs:
            if rung.name == name:
                return rung
        raise KeyError(name)

    @property
    def stamps(self) -> tuple[RungStamp, ...]:
        """Every rung's stamp, in run order."""
        return tuple(r.stamp for r in self.rungs)

    def start(self, item: I) -> LadderRun[I, V]:
        """A fresh run of this ladder on one input."""
        return LadderRun(self, item)


@dataclass
class LadderRun(Generic[I, V]):
    """One input's way up one ladder: a pure stepper the shell drives.

    The shell calls :meth:`next_rung` with the availability as it stands now,
    runs the returned rung (its own ``decide`` or the shell's binding), and
    hands the verdict back to :meth:`record`, until :meth:`next_rung` returns
    ``None``. :meth:`settled` then says what stands.
    """

    ladder: Ladder[I, V]
    item: I
    _position: int = 0
    _pending: Rung[I, V] | None = None
    _provisional: tuple[V, RungStamp] | None = None
    _confirmed: bool = False
    _trail: list[tuple[RungStamp, V]] = field(default_factory=list)
    _shadow: list[tuple[RungStamp, V]] = field(default_factory=list)

    def next_rung(self, availability: Availability | None = None) -> Rung[I, V] | None:
        """The next rung to run on this input, or ``None`` when the ladder is settled.

        Before a provisional verdict, every non-confirmation rung is offered in
        cost order and skipped (an abstention) when it does not apply or is
        unavailable. After one, only a confirmation rung that confirms it is
        offered. A confirmation rung that cannot run, because it is unavailable
        or because its ``applies`` is false for this input, is not returned:
        its abstention replaces the provisional verdict here, with the
        confirming rung named as the decider, and it joins no trail since it
        never ran. An unconfirmed provisional verdict never stands on its own.
        Two confirmation rungs may confirm one verdict for different inputs
        (their ``applies`` split the inputs): one that does not
        apply passes the verdict on to the next, and abstains only when no
        later one runs. Once one has answered or abstained, no other runs.
        """
        if self._pending is not None:
            raise RuntimeError(f"rung {self._pending.name} was offered and never recorded")
        avail = availability or Availability()
        rungs = self.ladder.rungs
        passed: Rung[I, V] | None = None
        while self._position < len(rungs):
            rung = rungs[self._position]
            self._position += 1
            if self._provisional is None:
                if rung.confirming:
                    continue
                if avail.admits(rung) and rung.applies(self.item):
                    self._pending = rung
                    return rung
                continue
            if self._confirmed or self._provisional[0].value not in rung.confirms:
                continue
            if not rung.applies(self.item):
                # Another confirmation rung may see this input.
                passed = passed or rung
                continue
            if avail.admits(rung):
                self._pending = rung
                return rung
            # The confirming rung cannot run: it abstains, and its abstention
            # replaces the provisional verdict. It did not run, so it joins no
            # trail.
            self._settle_unconfirmed(rung)
        if passed is not None and not self._confirmed:
            self._settle_unconfirmed(passed)
        return None

    def _settle_unconfirmed(self, rung: Rung[I, V]) -> None:
        self._provisional = (self.ladder.abstain, rung.stamp)
        self._confirmed = True

    def record(self, rung: Rung[I, V], verdict: V) -> None:
        """Hand back the verdict of the rung :meth:`next_rung` offered."""
        if rung is not self._pending:
            raise RuntimeError(f"rung {rung.name} was not the rung offered")
        self._pending = None
        if rung.shadow:
            self._shadow.append((rung.stamp, verdict))
            return
        if rung.confirming:
            self._replace(rung, verdict)
            return
        self._trail.append((rung.stamp, verdict))
        if verdict != self.ladder.abstain:
            self._provisional = (verdict, rung.stamp)

    def _replace(self, rung: Rung[I, V], verdict: V) -> None:
        self._trail.append((rung.stamp, verdict))
        self._provisional = (verdict, rung.stamp)
        self._confirmed = True

    def settled(self) -> Settled[V]:
        """What stands: the provisional verdict and its rung, or ``ABSTAIN`` and no rung."""
        if self._pending is not None:
            raise RuntimeError(f"rung {self._pending.name} was offered and never recorded")
        trail, shadow = tuple(self._trail), tuple(self._shadow)
        if self._provisional is None:
            return Settled(self.ladder.abstain, None, trail, shadow)
        verdict, stamp = self._provisional
        return Settled(verdict, stamp, trail, shadow)


def settle(ladder: Ladder[I, V], item: I, availability: Availability | None = None) -> Settled[V]:
    """Run a ladder whose offered rungs all carry their own ``decide``.

    Raises ``ValueError`` when a rung that needs the shell's binding is offered.
    """
    run = ladder.start(item)
    while (rung := run.next_rung(availability)) is not None:
        if rung.decide is None:
            raise ValueError(f"rung {rung.name} needs the shell's binding")
        run.record(rung, rung.decide(item))
    return run.settled()


def annotation_is_current(recorded: str | None, current: str) -> bool:
    """Whether a derived annotation's stamp is the current generator's.

    A missing stamp is never current: a rung over a stale or unstamped
    annotation abstains rather than answer from it.
    """
    return recorded is not None and recorded == current


def stamp_guarded(
    rung: Rung[I, V],
    *,
    abstain: V,
    stamp_of: Callable[[I], str | None],
    current: str,
) -> Rung[I, V]:
    """``rung``, abstaining on any input whose annotation stamp is not ``current``.

    For a rung that reads a regenerable annotation (the structured triple, the
    modality record): a comparator over a stale triple is a
    confident wrong answer, so it says nothing instead.
    """
    decide = rung.decide
    if decide is None:
        raise ValueError(f"rung {rung.name}: guard the shell's binding instead")

    def guarded(item: I) -> V:
        if not annotation_is_current(stamp_of(item), current):
            return abstain
        return decide(item)

    return Rung(
        name=rung.name,
        version=rung.version,
        cost=rung.cost,
        decide=guarded,
        applies=rung.applies,
        confirms=rung.confirms,
        shadow=rung.shadow,
        endpoint=rung.endpoint,
        content_keyed=rung.content_keyed,
        bar=rung.bar,
    )
