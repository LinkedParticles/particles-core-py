# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Change or remove one subject link of a belief, and undo it.

The decision half of the change-subject operation, as a pure function over
plain values: the shell reads the belief's ordered link list and its
structured claim's bound subject, and this module says what the write is, or
why it is refused. Nothing here reads or writes a store.

Two rules hold for every plan:

- exactly one link changes: a swap puts the new subject in the old one's
  position, a removal drops it, an addition appends it, and the inverse of a
  removal puts it back where it was;
- the structured subject is never left outside the link set, the property
  ``L-STR-11`` checks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class SubjectChangeRefused(ValueError):
    """A change the decision refuses: a bad request or a guard (HTTP 400)."""


class SubjectChangeConflict(ValueError):
    """The belief's links are not what the change was planned against (HTTP 409)."""


@dataclass(frozen=True)
class SubjectChangePlan:
    """One link write: the full ordered lists before and after, and the structured subject."""

    before: tuple[str, ...]
    after: tuple[str, ...]
    removed: str | None
    added: str | None
    structured_before: str | None
    structured_after: str | None

    @property
    def subjectless(self) -> bool:
        """Whether the write leaves the belief with no subject (ruling 5)."""
        return not self.after


def plan_subject_change(
    links: Sequence[str],
    structured_subject_id: str | None,
    *,
    from_id: str,
    to_id: str | None,
    binds_new: bool = False,
) -> SubjectChangePlan:
    """Plan a swap (``to_id`` set) or a removal (``to_id`` is ``None``) of one link.

    ``binds_new`` is the shell's answer to whether the structured claim's
    subject term names the new Subject (``bind_subject_id`` against its name),
    asked only for a swap of the bound link.

    Raises:
        SubjectChangeRefused: ``from_id`` is not linked, ``to_id`` equals it,
            or ``to_id`` is already linked (a swap onto a present subject would
            silently be a removal).
    """
    before = tuple(links)
    if from_id not in before:
        raise SubjectChangeRefused(f"The belief has no link to subject {from_id!r}.")
    if to_id is not None and to_id == from_id:
        raise SubjectChangeRefused("The new subject is the one already linked; nothing changes.")
    if to_id is not None and to_id in before:
        raise SubjectChangeRefused(
            f"Subject {to_id!r} is already linked to this belief; remove the other link instead."
        )
    if to_id is None:
        after = tuple(sid for sid in before if sid != from_id)
    else:
        after = tuple(to_id if sid == from_id else sid for sid in before)

    structured_after = structured_subject_id
    if structured_subject_id == from_id:
        structured_after = to_id if (to_id is not None and binds_new) else None
    return SubjectChangePlan(
        before=before,
        after=after,
        removed=from_id,
        added=to_id,
        structured_before=structured_subject_id,
        structured_after=_within(structured_after, after),
    )


def plan_subject_add(
    links: Sequence[str], structured_subject_id: str | None, *, to_id: str
) -> SubjectChangePlan:
    """Plan adding one link at the end of a belief's links (the stitch card's link).

    The structured subject is unchanged. Its inverse, through :func:`plan_undo`,
    removes the one link again.

    Raises:
        SubjectChangeRefused: ``to_id`` is already linked.
    """
    before = tuple(links)
    if to_id in before:
        raise SubjectChangeRefused(f"Subject {to_id!r} is already linked to this belief.")
    after = (*before, to_id)
    return SubjectChangePlan(
        before=before,
        after=after,
        removed=None,
        added=to_id,
        structured_before=structured_subject_id,
        structured_after=_within(structured_subject_id, after),
    )


@dataclass(frozen=True)
class UndoTarget:
    """What a recorded subject write says it did, read from its event's payload."""

    before: tuple[str, ...]
    after: tuple[str, ...]
    structured_before: str | None
    structured_after: str | None


def undo_target_from_change(payload: Mapping[str, Any]) -> UndoTarget:
    """The target of a ``PARTICLE_SUBJECT_CHANGED`` event's payload."""
    structured = payload.get("structured_subject")
    structured = structured if isinstance(structured, Mapping) else {}
    return UndoTarget(
        before=_id_tuple(payload.get("before")),
        after=_id_tuple(payload.get("after")),
        structured_before=_opt_str(structured.get("before")),
        structured_after=_opt_str(structured.get("after")),
    )


def undo_target_from_relink(payload: Mapping[str, Any]) -> UndoTarget:
    """The target of a per-belief ``SUBJECTS_RELINKED`` event (an assign).

    Its ``before`` is empty by construction, since the in-place attach refuses
    a linked belief, and its structured subject was unbound before, since the
    attach binds only an unbound claim. Which of ``subject_ids`` it bound, the
    payload does not say, so ``structured_after`` is ``None`` and the inverse
    clears the binding by the never-outside-the-link-set rule instead.

    Raises:
        SubjectChangeRefused: The event is a batch relink, which records names,
            not one link per belief.
    """
    if payload.get("batch"):
        raise SubjectChangeRefused(
            "A batch relink cannot be undone per belief; change or remove the link instead."
        )
    return UndoTarget(
        before=(),
        after=_id_tuple(payload.get("subject_ids")),
        structured_before=None,
        structured_after=None,
    )


def plan_undo(
    target: UndoTarget, links: Sequence[str], structured_subject_id: str | None
) -> SubjectChangePlan:
    """The inverse of one recorded subject write, guarded on the belief's state.

    Undo applies only when the belief's ordered links equal what the write
    left (``target.after``); anything else means another write moved them
    since, and the operator changes the subject instead.

    Raises:
        SubjectChangeConflict: The links differ from ``target.after``.
        SubjectChangeRefused: The recorded write changed no link.
    """
    current = tuple(links)
    if current != target.after:
        raise SubjectChangeConflict(
            "The belief's subjects changed since that write; change the subject instead."
        )
    leaving = [sid for sid in target.after if sid not in target.before]
    arriving = [sid for sid in target.before if sid not in target.after]
    if not leaving and not arriving:
        raise SubjectChangeRefused("That write changed no subject link.")
    after = target.before
    if structured_subject_id == target.structured_after:
        structured_after = target.structured_before
    else:
        structured_after = structured_subject_id
    return SubjectChangePlan(
        before=current,
        after=after,
        removed=leaving[0] if leaving else None,
        added=arriving[0] if arriving else None,
        structured_before=structured_subject_id,
        structured_after=_within(structured_after, after),
    )


def _within(structured: str | None, links: Sequence[str]) -> str | None:
    """The structured subject, or ``None`` when it is not one of ``links`` (L-STR-11)."""
    return structured if structured is not None and structured in links else None


def _id_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        return ()
    return tuple(str(v) for v in value)


def _opt_str(value: object) -> str | None:
    return value if isinstance(value, str) else None
