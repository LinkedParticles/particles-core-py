# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""One Subject per pull request and per release; none for a commit, branch or task id.

A transcript names one pull request many ways (``#992``, ``PR #992``,
``particles-core-py#992``, ``Owner/particles-core-py#992``, its URL), and one release
many more (``v1.2.3``, ``1.2.3 release``, ``particles-core-py 1.2.3``, an image
tag). This module reads such a name, places it in a repository, and gives it
one identity, an ``ExternalRef`` in the ``work`` namespace. It also reads the
names that should not be Subjects at all: commit ids, branch names and
background-task ids.

Everything here is pure over plain values. What the namespace's repository
is, which tags it has and which commits it holds are the caller's to supply
(the gate from configuration, the fold verb from a checkout), and a name the
caller cannot place is refused with a reason, never guessed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

# Re-exported: the gate and the fold read the default from here.
from particles.config import DEFAULT_BRANCH_PREFIXES as DEFAULT_BRANCH_PREFIXES

#: The ``ExternalRef.namespace`` of every change and release identity.
WORK_REF_NAMESPACE = "work"

#: The ``subject_class`` of a pull request or issue, and of a release.
CHANGE_CLASS = "artifact:change"
RELEASE_CLASS = "artifact:release"

#: The gate classes (disposition table gains these five).
CHANGE_REF = "change_ref"
RELEASE_REF = "release_ref"
COMMIT_ID = "commit_id"
BRANCH_NAME = "branch_name"
TASK_ID = "task_id"
WORK_CLASSES: tuple[str, ...] = (CHANGE_REF, RELEASE_REF, COMMIT_ID, BRANCH_NAME, TASK_ID)


#: The shortest hex string read as a commit id (git's default abbreviation).
MIN_COMMIT_HEX = 7


class WorkKind(StrEnum):
    """What a work identifier names."""

    CHANGE = "change"
    RELEASE = "release"
    COMMIT = "commit"
    BRANCH = "branch"
    TASK = "task"


_TOKEN_CLASS = {
    WorkKind.CHANGE: CHANGE_REF,
    WorkKind.RELEASE: RELEASE_REF,
    WorkKind.COMMIT: COMMIT_ID,
    WorkKind.BRANCH: BRANCH_NAME,
    WorkKind.TASK: TASK_ID,
}


@dataclass(frozen=True)
class WorkId:
    """A name that is nothing but a work identifier, as read.

    ``bare`` means the name does not say where it belongs: a change with no
    repository, a release with no product, a commit with no ``commit`` word.
    """

    kind: WorkKind
    bare: bool
    owner: str | None = None
    repo: str | None = None
    number: int | None = None
    product: str | None = None
    version: str | None = None
    value: str | None = None

    @property
    def token_class(self) -> str:
        """The gate class of this identifier."""
        return _TOKEN_CLASS[self.kind]


@dataclass(frozen=True)
class WorkRepository:
    """What is known about the repository a namespace's bare names belong to.

    ``slug`` is ``Owner/repo``. ``has_tag`` and ``has_commit`` are ``None`` when
    no checkout was given, which refuses every name that needs them.
    ``products`` are the other names this repository's releases are written
    under (``particles 1.2.3``); the repository's own name always counts.
    """

    slug: str
    has_tag: Callable[[str], bool] | None = None
    has_commit: Callable[[str], bool] | None = None
    products: frozenset[str] = frozenset()

    @property
    def name(self) -> str:
        """The repository's name, without its owner."""
        return self.slug.partition("/")[2] or self.slug


@dataclass(frozen=True)
class WorkPlacement:
    """The identity a change or release name is placed at."""

    ref_id: str
    canonical_name: str
    subject_class: str


class Refusal(StrEnum):
    """Why a work identifier was not placed or retired."""

    NO_REPOSITORY = "a bare spelling, and the namespace has no repository"
    UNKNOWN_REPOSITORY = "names a repository without its owner that the namespace does not know"
    OTHER_PRODUCT = "another product's version"
    NO_TAG = "no such release tag"
    NO_TAGS = "a bare version, and no checkout's tags were given"
    OUTSIDE_NAMESPACE = "a bare spelling not all of whose sources are in the namespace"
    OTHER_REPOSITORY_IN_CLAIMS = "its claims name another repository"
    NOT_A_COMMIT = "a hex string that names no commit in the checkout"
    SHORT_HEX = "shorter than the minimum commit prefix"


_OWNER = r"[A-Za-z0-9][\w.-]*"
_REPO = r"[A-Za-z0-9][\w.-]*"
_PR_URL = re.compile(
    rf"(?:https?://)?(?:www\.)?github\.com/(?P<owner>{_OWNER})/(?P<repo>{_REPO})"
    r"/(?:pull|issues)/(?P<n>\d+)(?:[/#][\w/#.-]*)?",
    re.I,
)
_PR_PATH = re.compile(
    rf"(?:(?P<owner>{_OWNER})/)?(?P<repo>{_REPO})/(?:pull|issues)/(?P<n>\d+)", re.I
)
_PR_REPO = re.compile(
    rf"(?:(?P<owner>{_OWNER})/)?(?P<repo>{_REPO})\s?(?:(?:PR|pull request|issue)\s*)?#(?P<n>\d+)",
    re.I,
)
_PR_WORDS = frozenset({"pr", "issue", "pull", "gh"})
_PR_BARE = re.compile(r"(?P<word>PR|pull request|issue|GH)?(?:\s*#?\s*|-)(?P<n>\d+)", re.I)
_COMMIT = re.compile(r"(?P<word>(?:commit|sha|rev)\s+)?(?P<h>[0-9a-f]{7,40})", re.I)
_RELEASE = re.compile(
    r"(?:(?P<pre>[A-Za-z][\w./:-]*?)(?:\s+version\s+|\s+|@|:|==))??"
    r"(?P<word>(?:version|release|tag)\s+)?v?(?P<ver>\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?)"
    r"(?:\s+(?P<post>release|tag|version))?",
    re.I,
)
_TASK = re.compile(
    r"(?:(?:background\s+)?task\s+|task_|task-)(?P<t>[a-z0-9]{8,12})(?:\s+background task)?",
    re.I,
)
_BRANCH_WRAP = re.compile(r"(?:branch\s+|origin/|refs/heads/)?(?P<b>\S+?)(?:\s+branch)?", re.I)
_FILE_EXT = re.compile(
    r"\.(?:md|markdown|rst|txt|py|pyi|json|jsonld|ya?ml|toml|ttl|cfg|ini|sh|js|ts|tsx|html?|css"
    r"|svg|lock|csv)$",
    re.I,
)
_HAS_DIGIT = re.compile(r"\d")
_HAS_HEX_LETTER = re.compile(r"[a-f]", re.I)
_MAX_NAME = 120


def parse_work_id(
    name: str, *, branch_prefixes: Sequence[str] = DEFAULT_BRANCH_PREFIXES
) -> WorkId | None:
    """Read ``name`` as a work identifier, or return ``None``.

    Only a name that is nothing but the identifier is read: ``PR #992 review``
    is not. The order matters where shapes overlap: a branch such as
    ``claude/abc1234`` is read before the hex inside it.
    """
    s = name.strip().strip("`").strip()
    if not s or len(s) > _MAX_NAME:
        return None

    for pattern in (_PR_URL, _PR_PATH):
        m = pattern.fullmatch(s)
        if m:
            return WorkId(
                WorkKind.CHANGE, bare=False, owner=m["owner"], repo=m["repo"], number=int(m["n"])
            )
    m = _PR_REPO.fullmatch(s)
    if m and not m["repo"].isdigit() and m["repo"].lower() not in _PR_WORDS:
        return WorkId(
            WorkKind.CHANGE, bare=False, owner=m["owner"], repo=m["repo"], number=int(m["n"])
        )
    m = _PR_BARE.fullmatch(s)
    if m and ("#" in s or m["word"]):
        return WorkId(WorkKind.CHANGE, bare=True, number=int(m["n"]))

    m = _TASK.fullmatch(s)
    if m and _HAS_DIGIT.search(m["t"]):
        return WorkId(WorkKind.TASK, bare=False, value=m["t"].lower())

    m = _BRANCH_WRAP.fullmatch(s)
    if m:
        branch = m["b"]
        if any(branch.startswith(p) and len(branch) > len(p) for p in branch_prefixes) and not (
            _FILE_EXT.search(branch)
        ):
            return WorkId(WorkKind.BRANCH, bare=branch == s, value=branch)

    m = _COMMIT.fullmatch(s)
    if m and _HAS_HEX_LETTER.search(m["h"]) and _HAS_DIGIT.search(m["h"]):
        return WorkId(WorkKind.COMMIT, bare=m["word"] is None, value=m["h"].lower())

    m = _RELEASE.fullmatch(s)
    if m:
        pre = (m["pre"] or "").strip().rstrip(":@").lower() or None
        return WorkId(
            WorkKind.RELEASE,
            bare=pre is None and m["word"] is None and m["post"] is None,
            product=pre,
            version=m["ver"],
        )
    return None


def _match_slug(repo_name: str, known: Sequence[str]) -> str | None:
    for slug in known:
        if slug.partition("/")[2].lower() == repo_name.lower():
            return slug
    return None


def _is_own_product(product: str, repository: WorkRepository) -> bool:
    names = {repository.name.lower(), *(p.lower() for p in repository.products)}
    last = product.rsplit("/", 1)[-1]
    return product in names or last in names


def place_work_id(
    work_id: WorkId,
    repository: WorkRepository | None,
    *,
    related: Sequence[str] = (),
) -> WorkPlacement | Refusal:
    """The identity a change or release is placed at, or why it is not.

    A change that names its repository with its owner is placed by its own
    words. One that names only the repository is placed when that is the
    namespace's repository or one of ``related`` (``Owner/repo``). A bare
    change goes to the namespace's repository. A release with no product, or
    with one of the repository's product names, is this repository's release,
    and needs the tag when a checkout's tags are known (always, when bare).
    """
    if work_id.kind is WorkKind.CHANGE:
        assert work_id.number is not None
        known = ([repository.slug] if repository else []) + list(related)
        if work_id.owner and work_id.repo:
            spelled = f"{work_id.owner}/{work_id.repo}"
            slug = next((k for k in known if k.lower() == spelled.lower()), spelled)
        elif work_id.repo:
            matched = _match_slug(work_id.repo, known)
            if matched is None:
                return Refusal.UNKNOWN_REPOSITORY
            slug = matched
        elif repository is not None:
            slug = repository.slug
        else:
            return Refusal.NO_REPOSITORY
        return WorkPlacement(
            ref_id=f"change:{slug.lower()}#{work_id.number}",
            canonical_name=f"{slug}#{work_id.number}",
            subject_class=CHANGE_CLASS,
        )
    if work_id.kind is WorkKind.RELEASE:
        assert work_id.version is not None
        if repository is None:
            return Refusal.NO_REPOSITORY
        if work_id.product is not None and not _is_own_product(work_id.product, repository):
            return Refusal.OTHER_PRODUCT
        tag = f"v{work_id.version}"
        if repository.has_tag is None:
            if work_id.bare:
                return Refusal.NO_TAGS
        elif not (repository.has_tag(tag) or repository.has_tag(work_id.version)):
            return Refusal.NO_TAG
        return WorkPlacement(
            ref_id=f"release:{repository.slug.lower()}@{tag}",
            canonical_name=f"{repository.slug}@{tag}",
            subject_class=RELEASE_CLASS,
        )
    raise ValueError(f"a {work_id.kind.value} is not placed; it is suppressed or retired")


def is_suppressible(work_id: WorkId, repository: WorkRepository | None) -> Refusal | None:
    """``None`` when a commit, branch or task id is not a Subject; else why it is left.

    A branch and a task id always qualify. A commit does when its name says
    ``commit``, or when the checkout resolves its hex to a commit: a bare hex
    string is as often a particle, record or key id as a commit.
    """
    if work_id.kind is WorkKind.COMMIT:
        assert work_id.value is not None
        if len(work_id.value) < MIN_COMMIT_HEX:
            return Refusal.SHORT_HEX
        if not work_id.bare:
            return None
        if repository is None or repository.has_commit is None:
            return Refusal.NOT_A_COMMIT
        return None if repository.has_commit(work_id.value) else Refusal.NOT_A_COMMIT
    if work_id.kind in (WorkKind.BRANCH, WorkKind.TASK):
        return None
    raise ValueError(f"a {work_id.kind.value} is placed, not suppressed")


_PR_WORD = r"(?:PR|pull request|issue)"
_OWNER_REPO_NUMBER = re.compile(r"(?<![\w/])([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)#(\d+)\b")


def claims_name_other_repository(
    texts: Collection[str], number: int, own_slug: str, related: Sequence[str] = ()
) -> bool:
    """Whether a bare change's claims say it belongs to another repository.

    Only a statement about the number itself counts: ``PR #1 in the
    particles-standard repository``, ``Org/core#1``, or ``core PR #1`` for a
    related repository ``core``. A claim that merely names another repository
    near the number (a pull request that edits that repository's overlay) does
    not, since a fold refused for it only stays split.
    """
    own_name = own_slug.partition("/")[2].lower()
    related_names = {r.partition("/")[2].lower() for r in related} - {own_name}
    in_the_repo = re.compile(
        rf"#{number}\b,?\s+(?:is\s+|was\s+)?in the ([A-Za-z0-9][\w.-]*) repo(?:sitory)?\b",
        re.I,
    )
    for text in texts:
        for m in in_the_repo.finditer(text):
            if m.group(1).lower() != own_name:
                return True
        for m in _OWNER_REPO_NUMBER.finditer(text):
            slug = m.group(1)
            if (
                int(m.group(2)) == number
                and slug.lower() != own_slug.lower()
                and slug.partition("/")[2].lower() not in ("pr", "issue", "pull")
            ):
                return True
        for name in related_names:
            if re.search(rf"\b{re.escape(name)}\s?(?:{_PR_WORD}\s*)?#{number}\b", text, re.I):
                return True
    return False


# --- The fold planner ------------------------------------------


@dataclass(frozen=True)
class StoredWorkSubject:
    """A stored Subject named like a work identifier, as the shell gathered it.

    ``in_namespace`` is true when every source of its claims belongs to the
    namespace being folded. ``work_ref`` is the ``work`` ref it already
    carries, if any. ``claim_texts`` are some of its active claims, read for
    the other-repository refusal.
    """

    subject_id: str
    name: str
    active_claims: int
    in_namespace: bool
    work_ref: str | None = None
    claim_texts: tuple[str, ...] = ()


@dataclass(frozen=True)
class WorkGroup:
    """One identity and the stored Subjects that fold into it.

    ``target_id`` keeps its id and gains the identity (``anchor``) when it
    does not carry the ref yet; each of ``source_ids`` merges into it.
    """

    placement: WorkPlacement
    target_id: str
    target_name: str
    source_ids: tuple[str, ...]
    source_names: tuple[str, ...]
    anchor: bool


@dataclass(frozen=True)
class WorkRefusal:
    """A stored Subject left as it is, and why."""

    subject_id: str
    name: str
    kind: WorkKind
    reason: Refusal


@dataclass(frozen=True)
class WorkRetirement:
    """A stored commit, branch or task-id Subject the retire part deletes."""

    subject_id: str
    name: str
    kind: WorkKind
    active_claims: int


@dataclass
class WorkFoldPlan:
    """What ``subjects fold-work-ids`` would do, decided over plain values."""

    groups: list[WorkGroup] = field(default_factory=list)
    refusals: list[WorkRefusal] = field(default_factory=list)
    retirements: list[WorkRetirement] = field(default_factory=list)

    @property
    def merges(self) -> int:
        """How many Subjects merge into another."""
        return sum(len(g.source_ids) for g in self.groups)


def plan_work_fold(
    subjects: Sequence[StoredWorkSubject],
    repository: WorkRepository | None,
    *,
    related: Sequence[str] = (),
    branch_prefixes: Sequence[str] = DEFAULT_BRANCH_PREFIXES,
    retire: bool = False,
) -> WorkFoldPlan:
    """Decide the fold (and, with ``retire``, the retirement) of stored Subjects. Pure.

    A bare spelling is placed only when every source of its claims is in the
    namespace, and a bare change only when its claims name no other
    repository. A stored release needs its tag whenever tags are known. In
    each group the Subject that already carries the identity is the target,
    else the one with the most active claims (by name on a tie).
    """
    plan = WorkFoldPlan()
    placed: dict[str, list[tuple[StoredWorkSubject, WorkPlacement]]] = {}
    for subject in subjects:
        work_id = parse_work_id(subject.name, branch_prefixes=branch_prefixes)
        if work_id is None:
            continue
        if work_id.kind in (WorkKind.CHANGE, WorkKind.RELEASE):
            refusal: Refusal | None = None
            if work_id.bare and not subject.in_namespace:
                refusal = Refusal.OUTSIDE_NAMESPACE
            if (
                refusal is None
                and work_id.kind is WorkKind.CHANGE
                and work_id.bare
                and repository is not None
                and work_id.number is not None
                and claims_name_other_repository(
                    subject.claim_texts, work_id.number, repository.slug, related
                )
            ):
                refusal = Refusal.OTHER_REPOSITORY_IN_CLAIMS
            outcome: WorkPlacement | Refusal = (
                refusal
                if refusal is not None
                else place_work_id(work_id, repository, related=related)
            )
            if isinstance(outcome, Refusal):
                plan.refusals.append(
                    WorkRefusal(subject.subject_id, subject.name, work_id.kind, outcome)
                )
                continue
            placed.setdefault(outcome.ref_id, []).append((subject, outcome))
            continue
        if not retire:
            continue
        why = is_suppressible(work_id, repository)
        if why is None and not subject.in_namespace:
            why = Refusal.OUTSIDE_NAMESPACE
        if why is not None:
            plan.refusals.append(WorkRefusal(subject.subject_id, subject.name, work_id.kind, why))
            continue
        plan.retirements.append(
            WorkRetirement(subject.subject_id, subject.name, work_id.kind, subject.active_claims)
        )

    for ref_id in sorted(placed):
        members = placed[ref_id]
        holders = [s for s, _ in members if s.work_ref == ref_id]
        target = (
            holders[0]
            if holders
            else max(members, key=lambda m: (m[0].active_claims, m[0].name))[0]
        )
        placement = members[0][1]
        sources = [s for s, _ in members if s.subject_id != target.subject_id]
        anchor = target.work_ref != ref_id or target.name != placement.canonical_name
        if not sources and not anchor:
            continue
        plan.groups.append(
            WorkGroup(
                placement=placement,
                target_id=target.subject_id,
                target_name=target.name,
                source_ids=tuple(s.subject_id for s in sources),
                source_names=tuple(s.name for s in sources),
                anchor=anchor,
            )
        )
    return plan
