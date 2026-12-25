# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The pure rules of a written group title.

A group of a neighbourhood overview may carry a title a model wrote from the
store's claims. Three decisions about a title are pure functions over plain
values, and they live here:

- which claims a title is written from (:func:`choose_brief`);
- whether an answer is stored as a title (:func:`check_title`);
- whether a stored title still belongs to a group of a later division
  (:func:`title_matches`, :func:`match_titles`).

Nothing here reads a store, calls a model or imports a library. A title is a
caption the engine composed, never a belief: it feeds no rank, no confidence
and no cut.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

#: The length a model is asked for, and the length an answer is held to. The
#: model does not count characters: asked for 60, it wrote up to 71 in two
#: trials, and each over-long answer read named its group (ruling 9).
TITLE_ASK_CHARS = 60
TITLE_MAX_CHARS = 80

_URL = re.compile(r"https?://|www\.", re.IGNORECASE)
#: An HTML tag, a Markdown link, a backtick, a heading mark, or a pair of
#: emphasis marks around text. An underscore inside an identifier
#: (``valid_until``) and a lone asterisk are not markup.
_MARKUP = re.compile(
    r"<[^>]*>"  # a tag
    r"|\[[^\]]*\]\("  # a Markdown link
    r"|`"
    r"|\*{1,2}[^*\s](?:[^*]*[^*\s])?\*{1,2}"  # *emphasis*
    r"|(?<![A-Za-z0-9])_{1,2}[^_\s](?:[^_]*[^_\s])?_{1,2}(?![A-Za-z0-9])"  # _emphasis_
    r"|^\s*#"  # a heading mark
)


#: A character that makes the text beside it part of one identifier: a
#: letter, a digit, an underscore, a hyphen, a dot or a slash.
_IN_A_NAME = r"[\w\-./]"


def names_anchor(title: str, anchor_name: str) -> bool:
    """Whether a title carries the anchor's name as a name of its own.

    The instruction tells the model not to name the anchor, since every group
    is a group of the anchor's neighbours and its name sets none of them
    apart. The name is matched as the request gave it, letter case included:
    under an anchor named "Particles", "the Particles store" names the anchor
    and "retired particles" uses a common noun. It does not count inside a
    longer identifier either, so ``particles-core-py`` and ``Particles.db``
    name other subjects. A refused answer is stored as no title and is not
    asked again until the group changes, so the rule errs towards letting a
    title through.
    """
    name = anchor_name.strip()
    if not name:
        return False
    return re.search(rf"(?<!{_IN_A_NAME}){re.escape(name)}(?!{_IN_A_NAME})", title) is not None


def check_title(
    answer: object, taken: Collection[str], *, anchor_name: str | None = None
) -> tuple[str | None, str]:
    """Whether a model's answer is stored as a title, and why not when it is not.

    Returns ``(title, "ok")`` or ``(None, reason)``. ``taken`` holds the
    case-folded titles the anchor's other groups carry, since a title has to
    tell its group apart from them. ``anchor_name`` is the name the request
    gave the anchor, and an answer that names it is refused.
    :func:`names_anchor` is the rule. An answer that fails is stored as no
    title; it is never repaired.
    """
    if answer is None:
        return None, "declined"
    if not isinstance(answer, str):
        return None, "not text"
    title = answer.strip()
    if not title:
        return None, "empty"
    if "\n" in title or "\r" in title:
        return None, "more than one line"
    if len(title) > TITLE_MAX_CHARS:
        return None, f"over {TITLE_MAX_CHARS} characters"
    if _URL.search(title):
        return None, "carries a URL"
    if _MARKUP.search(title):
        return None, "carries markup"
    if title.casefold() in taken:
        return None, "repeats another title"
    if anchor_name is not None and names_anchor(title, anchor_name):
        return None, "names the anchor"
    return title, "ok"


def title_matches(
    listed: Sequence[str],
    titled_members: Collection[str],
    group_members: Sequence[str],
    *,
    listed_size: int,
) -> bool:
    """Whether a stored title still belongs to a group.

    ``listed`` is the members the title's brief listed, ``titled_members``
    every member of the group it was written for, and ``group_members`` the
    present group, most linked first. The rule has two halves: more than half
    of the listed members are in the present group, and more than half of the
    present group's first ``listed_size`` members were in the titled group.
    The first half lets a title match at most one group of a division, since
    groups share no member. The second drops a title from a group that has
    taken in a new most-linked core. One half is a property of the rule, not a
    setting.
    """
    if not listed or not group_members:
        return False
    present = set(group_members)
    kept = sum(1 for sid in listed if sid in present)
    if 2 * kept <= len(listed):
        return False
    head = group_members[:listed_size]
    known = sum(1 for sid in head if sid in titled_members)
    return 2 * known > len(head)


@dataclass(frozen=True)
class StoredTitleKey:
    """What a stored title is matched on: the membership it was written for."""

    listed: tuple[str, ...]
    members: frozenset[str]
    written_at: datetime


def match_titles(
    stored: Sequence[StoredTitleKey],
    groups: Sequence[Sequence[str]],
    *,
    listed_size: int,
) -> dict[int, int]:
    """Which stored title each group carries: group index to stored index.

    A group carries at most one title, the newest that matches it (ties to the
    earlier row, so the result does not depend on a dictionary's order). The
    comparison is always against the membership stored at writing: a match
    never updates it, so a group cannot keep a title by drifting a little
    each night.
    """
    best: dict[int, int] = {}
    for stored_index, key in enumerate(stored):
        for group_index, members in enumerate(groups):
            if not title_matches(key.listed, key.members, members, listed_size=listed_size):
                continue
            held = best.get(group_index)
            if held is None or stored[held].written_at < key.written_at:
                best[group_index] = stored_index
            break  # the first half lets a title match one group only
    return best


@dataclass(frozen=True)
class BriefClaim:
    """One claim a brief may quote: its id, text, subjects and score."""

    particle_id: str
    content: str
    subject_ids: frozenset[str]
    effective_confidence: float


@dataclass(frozen=True)
class BriefMember:
    """One listed member of a group, with the claims quoted about it."""

    subject_id: str
    #: Links to the anchor's other neighbours that stay inside the group, and
    #: those that leave it. A member most of whose links leave sits in the
    #: group by a narrow margin.
    links_inside: int
    links_outside: int
    claim_ids: tuple[str, ...]


@dataclass(frozen=True)
class GroupBrief:
    """What one group's title is written from."""

    #: Every member of the group, most linked first.
    members: tuple[str, ...]
    listed: tuple[BriefMember, ...]
    #: Claims that name two or more members, those naming the most first.
    joining_ids: tuple[str, ...]
    #: Every quoted claim's text, by id, in the order the brief quotes them.
    claims: Mapping[str, str]

    @property
    def basis_particle_ids(self) -> tuple[str, ...]:
        return tuple(self.claims)


def one_line(text: str) -> str:
    """A claim's text on one line, as a brief quotes it."""
    return " ".join(text.split())


def choose_brief(
    members: Sequence[str],
    *,
    anchor: str,
    neighbours: Collection[str],
    claims_of: Mapping[str, Sequence[BriefClaim]],
    joining: Sequence[BriefClaim],
    links_inside: Mapping[str, int],
    links_total: Mapping[str, int],
    listed_size: int,
    claims_per_member: int,
    joining_claims: int,
) -> GroupBrief:
    """Choose what one group's title is written from.

    ``members`` is the group, most linked first. ``claims_of`` holds, per
    listed member, the claims the default lens shows about it, and ``joining``
    the claims in the lens that name two or more of the anchor's neighbours.

    For each of the first ``listed_size`` members the brief quotes its
    ``claims_per_member`` claims of highest effective confidence, preferring a
    claim that names neither the anchor nor another neighbour, because such a
    claim says what the member is. It then quotes up to ``joining_claims``
    claims that name two or more members of the group, those naming the most
    members first. No claim is quoted twice. Ties break on the particle id, so
    the same store state yields the same brief.
    """
    inside = set(members)
    others = set(neighbours) | {anchor}
    quoted: dict[str, str] = {}
    listed: list[BriefMember] = []
    for sid in members[:listed_size]:
        ranked = sorted(
            claims_of.get(sid, ()),
            key=lambda c: (
                bool((c.subject_ids - {sid}) & others),
                -c.effective_confidence,
                c.particle_id,
            ),
        )
        mine: list[str] = []
        for claim in ranked:
            if len(mine) >= claims_per_member:
                break
            if claim.particle_id in quoted:
                continue
            quoted[claim.particle_id] = one_line(claim.content)
            mine.append(claim.particle_id)
        inside_links = links_inside.get(sid, 0)
        listed.append(
            BriefMember(
                subject_id=sid,
                links_inside=inside_links,
                links_outside=links_total.get(sid, 0) - inside_links,
                claim_ids=tuple(mine),
            )
        )
    candidates = sorted(
        (c for c in joining if c.particle_id not in quoted and len(c.subject_ids & inside) >= 2),
        key=lambda c: (-len(c.subject_ids & inside), -c.effective_confidence, c.particle_id),
    )
    joining_ids: list[str] = []
    for claim in candidates[:joining_claims]:
        quoted[claim.particle_id] = one_line(claim.content)
        joining_ids.append(claim.particle_id)
    return GroupBrief(
        members=tuple(members),
        listed=tuple(listed),
        joining_ids=tuple(joining_ids),
        claims=quoted,
    )
