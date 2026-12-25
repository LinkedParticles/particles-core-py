# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The pure replay: history-log rows in, git commits out (to §4).

Everything here is a function of plain values: the log rows, each belief's
claim text, each source's URI, and the erasure (what a hard delete removed).
No I/O. The helper (``helper.py``) gathers those values over HTTP and applies
the commits with ``git fast-import``.

**The tree.** A directory per Subject and one file per ACTIVE belief, sharded
so no directory is wide: ``subjects/<bb>/<slug>/_subject.md`` holds the
Subject's name as a heading, and ``subjects/<bb>/<slug>/<xx>/<id>.md`` one
belief linked to it, where ``<bb>`` is the first two hex digits of the SHA-1
of the slug and ``<xx>`` the first two characters of the belief's id, a UUID.
``unlinked/<xx>/<id>.md`` holds an ACTIVE belief with no Subject. A belief
file holds the claim text escaped by ``md_text`` and never changes, so its
text is one blob, streamed once and named by its mark afterwards.

**Slugs** are assigned once, when a Subject first appears in the replay, from
the name the log holds for it then; a collision takes the next numeric suffix.
Every clone replays from ``seq`` 1, so every clone assigns the same slugs.

**Commits.** One per log row, or per group of rows one operation wrote (one
extraction of one source, a reindex pass, a hard delete, the undated
retirements of the backfill). A group's rows are consecutive and each is
recorded within :data:`GROUP_GAP` of the one before, so whether a group is
closed is a function of the log and a clock reading, never of when a clone
fetched: the helper holds back a group that could still grow. Rows about a
belief that was never ACTIVE make no commit. Author and committer dates are
the log's ``recorded_at``. Messages and trailers carry full ids, and no
commit carries an operator event's free-text reason.

**Erasure.** A belief a hard delete removed is an empty ``<id>.deleted`` file
in every commit, a deleted source renders as ``[deleted source]``, and a
purged Subject as ``[deleted subject]`` in
``subjects/<bb>/deleted-<short id>/``. Counts in messages count surviving
beliefs only.

**Format.** :data:`FORMAT_VERSION` names everything a commit is made from
besides the log: the layout, each file's content and escaping, and each
message and trailer. Any change to any of them bumps it, and the helper stops
a clone made under another version.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from particles.core.lineage import LineageEvent, decide_successors
from particles.core.status import Status, StatusReason
from particles.render.escape import md_text

__all__ = [
    "BLOB_MARK_BASE",
    "Belief",
    "COMMITTER",
    "FORMAT_VERSION",
    "GROUP_GAP",
    "LATE_FACT",
    "Change",
    "Commit",
    "Erasure",
    "EventInfo",
    "MalformedBeliefId",
    "ReplayState",
    "Rewrite",
    "bucket",
    "close_groups",
    "erasure_from",
    "find_rewrite",
    "group_changes",
    "replay",
    "short_id",
    "slugify",
]

#: The commit format. Bump it with any change to the tree
#: layout, a file's content or escaping, or a message or trailer, and move the
#: pinned fixture's recorded ``HEAD`` with it
#: (``tests/fixtures/git_remote/pinned_log.json``). Version 1 was the first
#: slice's page per Subject; version 2 is the sharded directory per Subject;
#: version 3 also escapes ``::``, tags and unpaired backticks in a claim.
FORMAT_VERSION = 3

#: The fixed committer identity.
COMMITTER = "particles <history@particles.invalid>"

#: The most time between two rows of one group. A group whose last row is
#: younger than this, by the engine's clock, may still grow and is held back.
GROUP_GAP = timedelta(seconds=5)

#: A fact whose own time is this much older than the row that records it is a
#: late fact, and its commit carries an ``Effective:`` trailer.
LATE_FACT = timedelta(seconds=60)

#: Blob marks start here; a commit's mark is its last row's ``seq``, which
#: stays far below. Marks name objects in one fetch's stream and the marks
#: file, and never reach a commit, so they don't move a commit id.
BLOB_MARK_BASE = 1 << 40

_REINDEX = StatusReason.SUPERSEDED_BY_REINDEX.value
_CLAIMS_RETIRED = "CLAIMS_RETIRED"
_CORPUS_ENTRY_DELETED = "CORPUS_ENTRY_DELETED"

_SLUG_MAX = 60
_SUBJECT_FILE = "_subject.md"


# ---------------------------------------------------------------------------
# Plain values in
# ---------------------------------------------------------------------------


#: The shape every identifier from the engine must have before it reaches a
#: path, a commit message or a fast-import line: no separator, no whitespace,
#: no dot-dot (a UUID, a short hex id or an ``event:`` style token all fit).
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_:-]{0,127}")

#: A belief id as this SDK mints it: a UUID in canonical lower-case form. Only
#: this shape names a belief's file, so a prefix directory is two hex digits.
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class MalformedBeliefId(ValueError):
    """A belief id that is not a canonical UUID reached a path."""

    def __init__(self, identifier: str) -> None:
        super().__init__(identifier)
        self.identifier = identifier


def checked_id(value: Any, what: str) -> str:
    """``value`` as an identifier, or ``ValueError`` when it has the wrong shape."""
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValueError(f"the engine sent a malformed {what} id")
    return value


def _optional_id(value: Any, what: str) -> str | None:
    return None if value is None else checked_id(value, what)


def _check_value_ids(value: Mapping[str, Any] | None) -> None:
    if not value:
        return
    for key in ("source_entry_id", "supersedes"):
        _optional_id(value.get(key), key)
    for ref in value.get("refs") or []:
        if isinstance(ref, Mapping):
            _optional_id(ref.get("id"), "ref")


@dataclass(frozen=True)
class Change:
    """One history-log row, as ``GET /history`` serves it."""

    seq: int
    recorded_at: datetime
    kind: str
    principal: str | None = None
    particle_id: str | None = None
    subject_id: str | None = None
    event_id: str | None = None
    value: Mapping[str, Any] | None = None

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Change:
        """Read one row of the feed's JSON, refusing a malformed id (``ValueError``)."""
        value = raw.get("value")
        _check_value_ids(value)
        recorded = datetime.fromisoformat(str(raw["recorded_at"]).replace("Z", "+00:00"))
        if recorded.tzinfo is None:
            recorded = recorded.replace(tzinfo=UTC)
        return cls(
            seq=int(raw["seq"]),
            recorded_at=recorded,
            kind=str(raw["kind"]),
            principal=raw.get("principal"),
            particle_id=_optional_id(raw.get("particle_id"), "particle"),
            subject_id=_optional_id(raw.get("subject_id"), "subject"),
            event_id=_optional_id(raw.get("event_id"), "event"),
            value=value,
        )

    def get(self, key: str) -> Any:
        """A field of the row's value, or ``None``."""
        return None if self.value is None else self.value.get(key)


@dataclass(frozen=True)
class EventInfo:
    """What the records route serves of one operator event: its type and lineage keys."""

    event_type: str
    lineage: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Erasure:
    """What hard deletes removed, as far as the log read so far shows."""

    particles: frozenset[str] = frozenset()
    entries: frozenset[str] = frozenset()
    subjects: frozenset[str] = frozenset()

    def union(self, other: Erasure) -> Erasure:
        """Both erasures together."""
        return Erasure(
            particles=self.particles | other.particles,
            entries=self.entries | other.entries,
            subjects=self.subjects | other.subjects,
        )


def erasure_from(changes: Iterable[Change]) -> Erasure:
    """The erasure the rows themselves show.

    A ``deleted`` row names a removed belief. A ``CORPUS_ENTRY_DELETED`` event
    names the removed entry in its refs. A ``subject_created`` row whose name
    is null is a Subject an orphan purge removed.
    """
    particles: set[str] = set()
    entries: set[str] = set()
    subjects: set[str] = set()
    for change in changes:
        if change.kind == "deleted" and change.particle_id:
            particles.add(change.particle_id)
        elif change.kind == "operator_event" and change.get("type") == _CORPUS_ENTRY_DELETED:
            for ref in change.get("refs") or []:
                if ref.get("kind") == "corpus_entry":
                    entries.add(str(ref["id"]))
        elif change.kind == "subject_created" and change.subject_id and change.get("name") is None:
            subjects.add(change.subject_id)
    return Erasure(frozenset(particles), frozenset(entries), frozenset(subjects))


def short_id(identifier: str) -> str:
    """The short display form of a belief id."""
    return "p-" + re.sub(r"[^A-Za-z0-9]", "", identifier)[:8]


def _subject_short(identifier: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", identifier)[:8]


def slugify(name: str) -> str:
    """A file-name slug: lower-case ASCII letters and digits joined by hyphens."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", folded.lower()).strip("-")[:_SLUG_MAX].strip("-")
    return slug or "subject"


def bucket(slug: str) -> str:
    """A Subject directory's bucket: the first two hex digits of the SHA-1 of its slug."""
    return hashlib.sha1(slug.encode("utf-8"), usedforsecurity=False).hexdigest()[:2]


def _one_line(text: str) -> str:
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Replay state: serialisable, so a fetch resumes where the last one stopped
# ---------------------------------------------------------------------------


@dataclass
class Belief:
    """What the replay keeps of one belief between fetches."""

    source: str | None
    supersedes: str | None
    active: bool
    links: list[str] = field(default_factory=list)
    #: Whether a tree ever showed it: a belief born retired and never promoted was not.
    shown: bool = False
    #: The mark of its text's blob, once streamed.
    blob: int | None = None

    def encode(self) -> list[Any]:
        """A compact JSON-ready form."""
        return [
            self.source,
            self.supersedes,
            int(self.active),
            self.links,
            int(self.shown),
            self.blob,
        ]

    @classmethod
    def decode(cls, raw: Sequence[Any]) -> Belief:
        """Read the form :meth:`encode` wrote."""
        return cls(raw[0], raw[1], bool(raw[2]), list(raw[3]), bool(raw[4]), raw[5])


@dataclass
class ReplayState:
    """Where the replay stands after the last commit it made."""

    #: The last ``seq`` replayed, and the mark of the last commit made.
    cursor: int = 0
    head_mark: int | None = None
    slugs: dict[str, str] = field(default_factory=dict)
    names: dict[str, str | None] = field(default_factory=dict)
    subject_created_seq: dict[str, int] = field(default_factory=dict)
    #: Subjects whose ``_subject.md`` is in the tree.
    headed: set[str] = field(default_factory=set)
    #: Every belief the log has asserted. The helper backs this with a table it
    #: reads one belief at a time, so a pull loads only the beliefs it touches.
    beliefs: MutableMapping[str, Belief] = field(default_factory=dict)
    #: The next free blob mark.
    next_blob: int = BLOB_MARK_BASE
    #: Texts fetched for beliefs not yet streamed (born retired, still held),
    #: so a later promotion can stream them without fetching them again.
    unstreamed: dict[str, str] = field(default_factory=dict)
    #: Rows whose ``supersedes`` names the key, in log order.
    pointers: dict[str, list[str]] = field(default_factory=dict)
    #: Lineage events referencing the key, in log order, and the events themselves.
    event_refs: dict[str, list[str]] = field(default_factory=dict)
    events: dict[str, EventInfo] = field(default_factory=dict)
    entry_first_seq: dict[str, int] = field(default_factory=dict)
    #: Each source's URI as the records route served it, for later messages.
    uris: dict[str, str | None] = field(default_factory=dict)
    erasure: Erasure = field(default_factory=Erasure)

    def to_json(self, *, beliefs: bool = True) -> dict[str, Any]:
        """A JSON-ready form; ``beliefs=False`` leaves the beliefs to the caller's table."""
        raw = {
            "format": FORMAT_VERSION,
            "cursor": self.cursor,
            "head_mark": self.head_mark,
            "slugs": self.slugs,
            "names": self.names,
            "subject_created_seq": self.subject_created_seq,
            "headed": sorted(self.headed),
            "next_blob": self.next_blob,
            "unstreamed": self.unstreamed,
            "pointers": self.pointers,
            "event_refs": self.event_refs,
            "events": {eid: [e.event_type, dict(e.lineage)] for eid, e in self.events.items()},
            "entry_first_seq": self.entry_first_seq,
            "uris": self.uris,
            "erasure": [
                sorted(self.erasure.particles),
                sorted(self.erasure.entries),
                sorted(self.erasure.subjects),
            ],
        }
        if beliefs:
            raw["beliefs"] = {pid: b.encode() for pid, b in self.beliefs.items()}
        return raw

    @classmethod
    def from_json(
        cls, raw: Mapping[str, Any], beliefs: MutableMapping[str, Belief] | None = None
    ) -> ReplayState:
        """Read the form :meth:`to_json` wrote; the caller has checked its format.

        ``beliefs`` replaces the form's own beliefs, for a caller that keeps them apart.
        """
        particles, entries, subjects = raw["erasure"]
        if beliefs is None:
            beliefs = {pid: Belief.decode(b) for pid, b in raw["beliefs"].items()}
        return cls(
            cursor=int(raw["cursor"]),
            head_mark=raw["head_mark"],
            slugs=raw["slugs"],
            names=raw["names"],
            subject_created_seq=raw["subject_created_seq"],
            headed=set(raw["headed"]),
            beliefs=beliefs,
            next_blob=int(raw["next_blob"]),
            unstreamed=raw["unstreamed"],
            pointers=raw["pointers"],
            event_refs=raw["event_refs"],
            events={eid: EventInfo(e[0], e[1]) for eid, e in raw["events"].items()},
            entry_first_seq=raw["entry_first_seq"],
            uris=raw["uris"],
            erasure=Erasure(frozenset(particles), frozenset(entries), frozenset(subjects)),
        )


# ---------------------------------------------------------------------------
# Hard delete: does a new batch rewrite history this clone already holds?
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rewrite:
    """A hard delete reached into history this clone already holds."""

    seq: int
    recorded_at: datetime


def find_rewrite(
    state: ReplayState, changes: Sequence[Change], redacted_subjects: Iterable[str] = ()
) -> Rewrite | None:
    """The first row of ``changes`` that erases content at or before ``state.cursor``.

    ``redacted_subjects`` are Subjects already replayed whose ``subject_created``
    row the caller re-read and found redacted. A hard delete changes every
    commit from the first that showed deleted content, so a
    clone holding such a commit can't fast-forward.
    """
    redacted = set(redacted_subjects)
    for change in changes:
        if change.kind == "deleted" and change.particle_id in state.beliefs:
            return Rewrite(change.seq, change.recorded_at)
        if change.kind == "operator_event" and change.get("type") == _CORPUS_ENTRY_DELETED:
            for ref in change.get("refs") or []:
                if ref.get("kind") == "corpus_entry" and ref.get("id") in state.entry_first_seq:
                    return Rewrite(change.seq, change.recorded_at)
        if change.kind == "subject_deleted" and change.subject_id in redacted:
            return Rewrite(change.seq, change.recorded_at)
    return None


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------


@dataclass
class _Group:
    kind: str
    rows: list[Change]
    source: str | None = None
    asserted: set[str] = field(default_factory=set)
    retired: set[str] = field(default_factory=set)

    @property
    def last(self) -> Change:
        return self.rows[-1]


def _status(change: Change) -> str | None:
    value = change.get("status")
    return str(value) if value is not None else None


def _is_undated_retirement(change: Change) -> bool:
    return (
        change.kind == "status_changed"
        and change.get("retired_at") is None
        and _status(change) not in (None, Status.ACTIVE.value)
    )


def _starts(change: Change, state_source: Callable[[str], str | None]) -> _Group:
    if change.kind == "asserted":
        source = change.get("source_entry_id")
        group = _Group("extract" if source else "assert", [change], source=source)
        group.asserted.add(change.particle_id or "")
        return group
    if change.kind == "status_changed" and change.get("reason") == _REINDEX:
        pid = change.particle_id or ""
        group = _Group("reindex", [change], source=state_source(pid))
        group.retired.add(pid)
        return group
    if _is_undated_retirement(change):
        return _Group("undated", [change])
    if change.kind == "deleted":
        return _Group("erase", [change])
    return _Group("single", [change])


def _absorbs(group: _Group, change: Change, state_source: Callable[[str], str | None]) -> bool:
    if change.recorded_at - group.last.recorded_at > GROUP_GAP:
        return False
    pid = change.particle_id or ""
    kind = change.kind
    if group.kind in ("extract", "assert", "reindex"):
        if kind == "asserted":
            source = change.get("source_entry_id")
            if group.kind == "assert" or source is None:
                return False
            if group.source is None or source == group.source:
                group.source = source
                group.asserted.add(pid)
                return True
            return False
        if kind in ("linked", "unlinked", "pointer_set") and (
            pid in group.asserted or pid in group.retired
        ):
            return True
        if kind == "status_changed" and pid in group.asserted:
            return True
        if kind == "subject_created" and group.kind != "assert":
            return True
        if kind == "status_changed" and change.get("reason") == _REINDEX and group.kind != "assert":
            source = state_source(pid)
            if group.source is None or source == group.source:
                group.source = group.source or source
                group.retired.add(pid)
                group.kind = "reindex"
                return True
            return False
        return (
            kind == "operator_event"
            and change.get("type") == _CLAIMS_RETIRED
            and group.kind == "reindex"
        )
    if group.kind == "undated":
        return _is_undated_retirement(change) and change.recorded_at == group.last.recorded_at
    if group.kind == "erase":
        if kind in ("deleted", "unlinked", "subject_deleted"):
            return True
        return kind == "operator_event" and change.get("type") == _CORPUS_ENTRY_DELETED
    return False


def group_changes(
    changes: Sequence[Change], state_source: Callable[[str], str | None]
) -> list[_Group]:
    """Split consecutive rows into commit groups.

    ``state_source`` returns a belief's source entry id, from the replay so
    far; it is consulted only for a reindex retirement, whose own row does not
    carry the source.
    """
    groups: list[_Group] = []
    sources: dict[str, str | None] = {}

    def source_of(pid: str) -> str | None:
        return sources[pid] if pid in sources else state_source(pid)

    for change in changes:
        if change.kind == "asserted" and change.particle_id:
            sources[change.particle_id] = change.get("source_entry_id")
        if groups and _absorbs(groups[-1], change, source_of):
            groups[-1].rows.append(change)
            continue
        groups.append(_starts(change, source_of))
    return groups


def close_groups(groups: list[_Group], engine_now: datetime | None) -> list[_Group]:
    """The groups that can no longer grow, given the engine's clock reading.

    The last group is held back while a row recorded at ``engine_now`` or
    later could still join it, and always when the engine gave no clock
    reading (``None``). A single-row group of a kind that absorbs
    nothing is always closed.
    """
    if not groups:
        return groups
    last = groups[-1]
    if last.kind == "single":
        return groups
    # Without the engine's clock, a later row could still join the last group:
    # hold it back, so no clone commits a group a fresh clone would not.
    if engine_now is not None and engine_now - last.last.recorded_at > GROUP_GAP:
        return groups
    return groups[:-1]


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------


#: A file's content in a commit: a blob mark (a belief's text, streamed once),
#: inline text (a ``_subject.md``, an empty ``.deleted`` file), or ``None`` to
#: delete the path (a whole directory, for a deleted Subject).
FileContent = int | str | None


@dataclass(frozen=True)
class Commit:
    """One commit to write."""

    mark: int
    parent: int | None
    author: str
    email: str
    timestamp: int
    message: str
    #: Path to content, in the order fast-import applies them.
    files: Mapping[str, FileContent]
    #: The blobs this commit streams first: mark to content. A belief's text
    #: appears here once in a clone's whole history.
    blobs: Mapping[int, str] = field(default_factory=dict)


def _ident(principal: str | None) -> tuple[str, str]:
    raw = principal if principal else "particles"
    clean = re.sub(r"[<>\n\r]", "_", raw).strip() or "particles"
    return clean, f"{clean}@particles.invalid"


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fact_time(change: Change) -> datetime | None:
    key = "asserted_at" if change.kind == "asserted" else "retired_at"
    if change.kind not in ("asserted", "status_changed"):
        return None
    raw = change.get(key)
    if not raw:
        return None
    try:
        moment = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


class _Replayer:
    def __init__(
        self,
        state: ReplayState,
        texts: Callable[[str], str | None],
        uris: Mapping[str, str | None],
        events: Mapping[str, EventInfo],
    ) -> None:
        self.state = state
        self.texts = texts
        self.uris = uris
        self.events = events
        self.taken: set[str] = set(state.slugs.values())
        self.files: dict[str, FileContent] = {}
        self.blobs: dict[int, str] = {}
        #: Paths this commit adds that its parent's tree did not hold.
        self.added: set[str] = set()

    # -- names and paths -------------------------------------------------

    def slug(self, subject_id: str) -> str:
        known = self.state.slugs.get(subject_id)
        if known is not None:
            return known
        if subject_id in self.state.erasure.subjects:
            slug = f"deleted-{_subject_short(subject_id)}"
        else:
            name = self.state.names.get(subject_id)
            base = slugify(name) if name else f"subject-{_subject_short(subject_id)}"
            slug, n = base, 2
            while slug in self.taken:
                slug, n = f"{base}-{n}", n + 1
        self.state.slugs[subject_id] = slug
        self.taken.add(slug)
        return slug

    def heading(self, subject_id: str) -> str:
        if subject_id in self.state.erasure.subjects:
            return "[deleted subject]"
        name = self.state.names.get(subject_id)
        return md_text(name) if name else f"subject {_subject_short(subject_id)}"

    def directory(self, subject_id: str) -> str:
        slug = self.slug(subject_id)
        return f"subjects/{bucket(slug)}/{slug}"

    def file_path(self, home: str, pid: str) -> str:
        """A belief's path in ``home``: a Subject id, or ``""`` for ``unlinked/``."""
        if _UUID.fullmatch(pid) is None:
            raise MalformedBeliefId(pid)
        name = f"{pid}.deleted" if pid in self.state.erasure.particles else f"{pid}.md"
        parent = "unlinked" if home == "" else self.directory(home)
        return f"{parent}/{pid[:2]}/{name}"

    def source_label(self, entry_id: str | None) -> str:
        if entry_id is None:
            return "an unnamed source"
        if entry_id in self.state.erasure.entries:
            return "[deleted source]"
        uri = self.uris.get(entry_id)
        return _one_line(uri) if uri else f"entry {_subject_short(entry_id)}"

    # -- files ------------------------------------------------------------

    def put(self, path: str, content: FileContent) -> None:
        # A path added in this commit and dropped again (a belief asserted,
        # then linked, leaves ``unlinked/``) was never in the parent tree:
        # cancel it rather than stream a delete of nothing.
        if content is None and path in self.added:
            self.added.discard(path)
            del self.files[path]
            return
        if content is not None and path not in self.files:
            self.added.add(path)
        # Re-insert, so the dict's order is the order of the last operations:
        # a file written after its directory was deleted must follow the delete.
        self.files.pop(path, None)
        self.files[path] = content

    def content(self, pid: str) -> FileContent:
        if pid in self.state.erasure.particles:
            return ""
        state = self.state
        belief = state.beliefs[pid]
        mark = belief.blob
        if mark is None:
            text = self.texts(pid)
            if text is None:
                text = state.unstreamed.get(pid)
            if text is None:
                raise LookupError(pid)
            mark = state.next_blob
            state.next_blob += 1
            belief.blob = mark
            state.unstreamed.pop(pid, None)
            self.blobs[mark] = md_text(text) + "\n"
        return mark

    def homes(self, belief: Belief) -> list[str]:
        return list(belief.links) if belief.links else [""]

    def add_file(self, home: str, pid: str) -> None:
        if home:
            self.head(home)
        self.put(self.file_path(home, pid), self.content(pid))

    def drop_file(self, home: str, pid: str) -> None:
        self.put(self.file_path(home, pid), None)

    def head(self, subject_id: str) -> None:
        """Write ``_subject.md``: at creation, at a rename, or when a link finds none."""
        if subject_id not in self.state.headed:
            self.write_heading(subject_id)

    def write_heading(self, subject_id: str) -> None:
        self.state.headed.add(subject_id)
        path = f"{self.directory(subject_id)}/{_SUBJECT_FILE}"
        self.put(path, f"# {self.heading(subject_id)}\n")

    def show(self, pid: str) -> None:
        belief = self.state.beliefs[pid]
        belief.shown = True
        for home in self.homes(belief):
            self.add_file(home, pid)

    def hide(self, pid: str) -> None:
        belief = self.state.beliefs[pid]
        for home in self.homes(belief):
            self.drop_file(home, pid)

    # -- rows ---------------------------------------------------------------

    def apply(self, change: Change, notes: list[str]) -> bool:
        """Apply one row; return whether it concerns anything a tree ever showed."""
        state = self.state
        pid = change.particle_id or ""
        kind = change.kind
        if kind == "asserted":
            born_retired = bool(change.get("born_retired"))
            source = change.get("source_entry_id")
            predecessor = change.get("supersedes")
            state.beliefs[pid] = Belief(
                source=source, supersedes=predecessor, active=not born_retired
            )
            if source and source not in state.entry_first_seq:
                state.entry_first_seq[source] = change.seq
            if predecessor:
                state.pointers.setdefault(predecessor, []).append(pid)
            if born_retired:
                text = self.texts(pid)
                if text is not None:
                    state.unstreamed[pid] = text
                return False
            self.show(pid)
            if predecessor:
                notes.append(f"Supersedes: {predecessor}")
            return True
        if kind == "status_changed":
            belief = state.beliefs.get(pid)
            if belief is None:
                return False
            status = _status(change)
            was_active = belief.active
            now_active = status == Status.ACTIVE.value
            if was_active and not now_active:
                self.hide(pid)
                belief.active = False
                self.note_successors(pid, change, notes)
                return True
            belief.active = now_active
            if now_active and not was_active:
                # A held successor first shown now names its predecessor here,
                # since its assertion made no commit.
                if not belief.shown and belief.supersedes:
                    notes.append(f"Supersedes: {belief.supersedes}")
                self.show(pid)
                return True
            return belief.shown
        if kind == "pointer_set":
            predecessor = change.get("supersedes")
            belief = state.beliefs.get(pid)
            if belief is None:
                return False
            if predecessor:
                belief.supersedes = predecessor
                state.pointers.setdefault(predecessor, []).append(pid)
            return belief.shown
        if kind in ("linked", "unlinked"):
            belief = state.beliefs.get(pid)
            subject = change.subject_id or ""
            if belief is None or not subject:
                return False
            if kind == "linked" and subject not in belief.links:
                if belief.active and not belief.links:
                    self.drop_file("", pid)
                belief.links.append(subject)
                if belief.active:
                    self.add_file(subject, pid)
            elif kind == "unlinked" and subject in belief.links:
                belief.links.remove(subject)
                if belief.active:
                    self.drop_file(subject, pid)
                    if not belief.links:
                        self.add_file("", pid)
            return belief.shown
        if kind == "deleted":
            belief = state.beliefs.get(pid)
            if belief is None:
                return False
            if belief.active:
                self.hide(pid)
            belief.active = False
            state.unstreamed.pop(pid, None)
            return belief.shown
        if kind == "subject_created":
            subject = change.subject_id or ""
            state.names[subject] = change.get("name")
            state.subject_created_seq.setdefault(subject, change.seq)
            self.write_heading(subject)
            return True
        if kind == "renamed":
            subject = change.subject_id or ""
            self.slug(subject)
            state.names[subject] = change.get("new")
            if subject in state.headed:
                self.write_heading(subject)
            return True
        if kind == "subject_deleted":
            subject = change.subject_id or ""
            self.put(self.directory(subject), None)
            state.headed.discard(subject)
            return True
        if kind == "operator_event":
            event_id = change.event_id or ""
            info = self.events.get(event_id)
            if info is not None and info.lineage:
                state.events[event_id] = info
                for ref in change.get("refs") or []:
                    if ref.get("kind") == "particle":
                        state.event_refs.setdefault(str(ref["id"]), []).append(event_id)
            return True
        return True

    def note_successors(self, pid: str, change: Change, notes: list[str]) -> None:
        status = _status(change)
        if status is None:
            return
        try:
            status_enum = Status(status)
        except ValueError:
            return
        raw_reason = change.get("reason")
        reason = StatusReason(raw_reason) if isinstance(raw_reason, str) and raw_reason else None
        events = [
            LineageEvent(self.state.events[eid].event_type, self.state.events[eid].lineage)
            for eid in reversed(self.state.event_refs.get(pid, []))
            if eid in self.state.events
        ]
        lineage = decide_successors(
            pid,
            status=status_enum,
            reason=reason,
            pointer_ids=list(reversed(self.state.pointers.get(pid, []))),
            events=events,
        )
        notes.extend(f"Replaced-by: {successor}" for successor in lineage.successors)


def _subject_line(rep: _Replayer, group: _Group, visible: list[Change]) -> str:
    erased = rep.state.erasure.particles
    first = visible[0] if visible else group.rows[0]
    pid = first.particle_id or ""
    if group.kind in ("extract", "reindex"):
        learned = sum(
            1
            for c in group.rows
            if c.kind == "asserted" and c.particle_id not in erased and not c.get("born_retired")
        )
        source = rep.source_label(group.source)
        if group.kind == "reindex":
            retired = sum(1 for p in group.retired if p not in erased)
            return f"Re-extracted {source}: retired {retired}, learned {learned}"
        return f"Learned {learned} from {source}"
    if group.kind == "assert":
        return f"Learned {pid}"
    if group.kind == "undated":
        count = sum(1 for c in visible if c.particle_id not in erased)
        return f"Retired, time unknown: {count} beliefs"
    if group.kind == "erase":
        return "Erased by a hard delete"
    kind = first.kind
    if kind == "status_changed":
        status = _status(first) or "?"
        reason = first.get("reason")
        if status == Status.ACTIVE.value:
            return f"Restored {pid}"
        tail = f": {reason}" if reason else ""
        return f"Retired {pid} ({status}){tail}"
    if kind == "pointer_set":
        predecessor = first.get("supersedes") or ""
        return f"Recorded {pid} as replacing {predecessor}"
    if kind in ("linked", "unlinked"):
        slug = rep.slug(first.subject_id or "")
        verb, prep = ("Linked", "to") if kind == "linked" else ("Unlinked", "from")
        return f"{verb} {pid} {prep} {slug}"
    if kind == "subject_created":
        return f"Created subject {rep.slug(first.subject_id or '')}"
    if kind == "renamed":
        subject = first.subject_id or ""
        if subject in rep.state.erasure.subjects:
            old = new = "[deleted subject]"
        else:
            old = _one_line(first.get("old") or "")
            new = _one_line(first.get("new") or "")
        return f"Renamed {rep.slug(subject)}: {old} → {new}"
    if kind == "subject_deleted":
        return f"Deleted subject {rep.slug(first.subject_id or '')}"
    if kind == "operator_event":
        # The event's type only: never its free-text reason, for any caller.
        # Its ids ride in the Event: and Ref: trailers.
        info = rep.events.get(first.event_id or "")
        return str(first.get("type") or (info.event_type if info else "OPERATOR_EVENT"))
    return kind


def _event_trailers(change: Change) -> list[str]:
    trailers = [f"Event: {change.event_id}"]
    for ref in change.get("refs") or []:
        if isinstance(ref, Mapping) and ref.get("id"):
            trailers.append(f"Ref: {ref['id']}")
    return trailers


def replay(
    state: ReplayState,
    groups: Sequence[_Group],
    *,
    texts: Callable[[str], str | None],
    uris: Mapping[str, str | None],
    events: Mapping[str, EventInfo],
) -> list[Commit]:
    """Apply ``groups`` to ``state`` in order and return the commits they make.

    Mutates ``state``. ``texts`` returns a belief's claim text, or ``None``
    when the store no longer holds it; a missing text for a belief the
    erasure does not name raises ``LookupError``, since the replay can't then
    write the commit the same way a fresh clone would. A belief id that is not
    a canonical UUID raises :class:`MalformedBeliefId` before it reaches a path.
    """
    rep = _Replayer(state, texts, uris, events)
    commits: list[Commit] = []
    for group in groups:
        rep.files = {}
        rep.blobs = {}
        rep.added = set()
        notes: list[str] = []
        visible = [c for c in group.rows if rep.apply(c, notes)]
        state.cursor = group.last.seq
        if not visible:
            continue
        trailers: list[str] = list(dict.fromkeys(notes))
        late = [
            moment
            for c in group.rows
            if (moment := _fact_time(c)) is not None and moment < c.recorded_at - LATE_FACT
        ]
        if late:
            trailers.append(f"Effective: {_iso(min(late))}")
        for change in group.rows:
            if change.kind == "operator_event" and change.event_id:
                trailers.extend(_event_trailers(change))
        principal = next((c.principal for c in group.rows if c.principal), None)
        name, email = _ident(principal)
        message = _subject_line(rep, group, visible) + "\n"
        if trailers:
            message += "\n" + "\n".join(trailers) + "\n"
        mark = group.last.seq
        commits.append(
            Commit(
                mark=mark,
                parent=state.head_mark,
                author=name,
                email=email,
                timestamp=int(group.last.recorded_at.timestamp()),
                message=message,
                files=rep.files,
                blobs=rep.blobs,
            )
        )
        state.head_mark = mark
    return commits
