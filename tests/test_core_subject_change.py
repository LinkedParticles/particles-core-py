# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The pure plan of changing one subject link, and its Undo."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from particles.core.subject_change import (
    SubjectChangeConflict,
    SubjectChangeRefused,
    UndoTarget,
    plan_subject_add,
    plan_subject_change,
    plan_undo,
    undo_target_from_change,
    undo_target_from_relink,
)


class TestPlan:
    def test_swap_keeps_the_links_position(self) -> None:
        plan = plan_subject_change(["a", "b", "c"], None, from_id="b", to_id="x")
        assert plan.before == ("a", "b", "c")
        assert plan.after == ("a", "x", "c")
        assert (plan.removed, plan.added) == ("b", "x")
        assert not plan.subjectless

    def test_removal_keeps_the_rest_in_order(self) -> None:
        plan = plan_subject_change(["a", "b", "c"], None, from_id="a", to_id=None)
        assert plan.after == ("b", "c")
        assert (plan.removed, plan.added) == ("a", None)

    def test_removing_the_last_link_is_allowed(self) -> None:
        """Ruling 5: the belief returns to the subjectless queue."""
        plan = plan_subject_change(["a"], None, from_id="a", to_id=None)
        assert plan.after == ()
        assert plan.subjectless

    @pytest.mark.parametrize(
        ("links", "from_id", "to_id", "match"),
        [
            (["a"], "z", None, "no link"),
            (["a"], "a", "a", "nothing changes"),
            (["a", "b"], "a", "b", "already linked"),
        ],
    )
    def test_refusals(self, links: list[str], from_id: str, to_id: str | None, match: str) -> None:
        with pytest.raises(SubjectChangeRefused, match=match):
            plan_subject_change(links, None, from_id=from_id, to_id=to_id)

    def test_removal_clears_a_structured_subject_bound_to_it(self) -> None:
        plan = plan_subject_change(["a", "b"], "a", from_id="a", to_id=None)
        assert (plan.structured_before, plan.structured_after) == ("a", None)

    def test_swap_rebinds_when_the_term_names_the_new_subject(self) -> None:
        plan = plan_subject_change(["a"], "a", from_id="a", to_id="x", binds_new=True)
        assert plan.structured_after == "x"

    def test_swap_clears_when_the_term_does_not_name_the_new_subject(self) -> None:
        plan = plan_subject_change(["a"], "a", from_id="a", to_id="x", binds_new=False)
        assert plan.structured_after is None

    def test_a_structured_subject_bound_to_another_link_is_untouched(self) -> None:
        plan = plan_subject_change(["a", "b"], "b", from_id="a", to_id="x", binds_new=True)
        assert plan.structured_after == "b"

    def test_a_structured_subject_outside_the_links_is_cleared(self) -> None:
        """L-STR-11: the plan never leaves the binding outside the link set."""
        plan = plan_subject_change(["a", "b"], "stray", from_id="a", to_id=None)
        assert plan.structured_after is None


class TestUndo:
    def test_undo_of_a_swap_swaps_back_in_place(self) -> None:
        change = plan_subject_change(["a", "b", "c"], "b", from_id="b", to_id="x")
        target = UndoTarget(change.before, change.after, "b", change.structured_after)
        undo = plan_undo(target, change.after, change.structured_after)
        assert undo.after == ("a", "b", "c")
        assert (undo.removed, undo.added) == ("x", "b")
        # The swap cleared the binding (no rebind), and the Undo restores it.
        assert undo.structured_after == "b"

    def test_undo_of_a_removal_returns_the_link_to_its_position(self) -> None:
        change = plan_subject_change(["a", "b", "c"], None, from_id="b", to_id=None)
        target = UndoTarget(change.before, change.after, None, None)
        undo = plan_undo(target, change.after, None)
        assert undo.after == ("a", "b", "c")
        assert (undo.removed, undo.added) == (None, "b")

    def test_undo_is_refused_when_the_links_moved_since(self) -> None:
        target = UndoTarget(("a",), ("x",), None, None)
        with pytest.raises(SubjectChangeConflict, match="changed since"):
            plan_undo(target, ["y"], None)

    def test_a_structured_subject_moved_since_is_left_alone(self) -> None:
        target = UndoTarget(("a", "b"), ("x", "b"), "a", None)
        undo = plan_undo(target, ["x", "b"], "b")
        assert undo.structured_after == "b"

    def test_undo_of_an_assign_removes_its_links_and_clears_the_binding(self) -> None:
        """An assign recorded in today's payload shape is undoable."""
        target = undo_target_from_relink({"batch": False, "relinked": 1, "subject_ids": ["s"]})
        assert (target.before, target.after) == ((), ("s",))
        undo = plan_undo(target, ["s"], "s")
        assert undo.after == ()
        assert undo.subjectless
        assert undo.structured_after is None

    def test_a_batch_relink_is_refused(self) -> None:
        with pytest.raises(SubjectChangeRefused, match="batch"):
            undo_target_from_relink({"batch": True, "links": {}})

    def test_the_change_payload_round_trips(self) -> None:
        target = undo_target_from_change(
            {
                "before": ["a"],
                "after": ["b"],
                "structured_subject": {"before": "a", "after": None},
            }
        )
        assert target == UndoTarget(("a",), ("b",), "a", None)

    def test_a_write_that_changed_nothing_is_refused(self) -> None:
        with pytest.raises(SubjectChangeRefused, match="no subject link"):
            plan_undo(UndoTarget(("a",), ("a",), None, None), ["a"], None)


_IDS = st.lists(st.sampled_from(list("abcdefgh")), unique=True, max_size=6)


@given(links=_IDS.filter(bool), data=st.data())
def test_one_link_changes_and_the_inverse_restores(links: list[str], data: st.DataObject) -> None:
    """For any link list and valid change: no duplicates, one link differs, Undo restores."""
    from_id = data.draw(st.sampled_from(links))
    absent = [c for c in "abcdefghij" if c not in links]
    to_id = data.draw(st.none() | st.sampled_from(absent))
    plan = plan_subject_change(links, None, from_id=from_id, to_id=to_id)

    assert len(set(plan.after)) == len(plan.after)
    assert set(plan.before) ^ set(plan.after) == {from_id} | ({to_id} if to_id else set())

    undo = plan_undo(UndoTarget(plan.before, plan.after, None, None), plan.after, None)
    assert undo.after == tuple(links)


class TestAdd:
    """The stitch card's link: one subject appended, undone by the same inverse."""

    def test_add_appends_and_keeps_the_structured_subject(self) -> None:
        plan = plan_subject_add(["a", "b"], "a", to_id="x")
        assert plan.after == ("a", "b", "x")
        assert (plan.removed, plan.added) == (None, "x")
        assert plan.structured_after == "a"

    def test_an_already_linked_subject_is_refused(self) -> None:
        with pytest.raises(SubjectChangeRefused):
            plan_subject_add(["a", "x"], None, to_id="x")

    def test_its_undo_removes_the_one_link(self) -> None:
        plan = plan_subject_add(["a"], "a", to_id="x")
        target = undo_target_from_change(
            {
                "before": list(plan.before),
                "after": list(plan.after),
                "structured_subject": {"before": "a", "after": "a"},
            }
        )
        undo = plan_undo(target, plan.after, "a")
        assert undo.after == ("a",)
        assert (undo.removed, undo.added) == ("x", None)
        assert undo.structured_after == "a"
