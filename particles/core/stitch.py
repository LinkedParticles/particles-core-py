# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""The pure half of the ``stitch`` pass's candidate half (§4, §5).

The structural half (:mod:`particles.core.subject_graph`) finds the stranded
regions: the islands and the outermost pendant regions. This module asks
which real link could hold each one on, and decides which regions get a card:

- **Inputs.** :class:`SubjectSide` is one subject as both questions see it:
  its id, its spellings (the canonical name first, then its aliases) and its
  external references. :class:`IdentityInput` is a stranded subject and a
  main-body subject that share a folded spelling; :class:`MentionInput` is a
  belief on a stranded subject and a main-body subject one of whose
  spellings occurs in its text.
- **Candidates.** :func:`identity_candidates` pairs the subjects through the
  folded-spelling index; :func:`mention_candidates` scans each
  region's beliefs once against the main body's spellings
  (:class:`NameIndex`, a lookup of every run of up to ten tokens, linear in
  the text).
- **The cheap rungs' decisions** (:func:`external_ref_conflict`,
  :func:`alias_collision`, :func:`verbatim_identifier`), declared as rungs in
  :mod:`particles.core.ladders`.
- **Which regions get a card** (:func:`select_regions`): only regions with an
  admitted ``YES``, the ones carded last run first, then new ones largest
  first, up to the cap.

**Folding.** A spelling is folded with ``str.lower``, as the alias index
folds it, after its runs of white space are collapsed to one space.

**Identifier-like**: a spelling of at least
:data:`MIN_IDENTIFIER_LENGTH` characters that carries a digit or one of
``. / _ # :``, has a capital after its first letter inside a word, or is two
or more words of which at least one is capitalised. A spelling that is not
identifier-like is a **common word**, whatever a dictionary says: ``Zep`` and
``Requests`` are common words here. A **bare file name** has a file extension
and no directory (``README.md``); a path is not bare. The rule, its minimum
length and the exclusion run in shadow until the owner's first labelled sheet
fixes them; a change is a new rung version.

Pure: no I/O, no logging.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from particles.core.rung_ladder import SubjectVerdict

__all__ = [
    "IDENTIFIER_RULE",
    "MAX_NAME_WORDS",
    "MIN_IDENTIFIER_LENGTH",
    "MIN_NAME_CHARS",
    "IdentityInput",
    "MentionInput",
    "NameIndex",
    "StrandedRegion",
    "SubjectSide",
    "alias_collision",
    "external_ref_conflict",
    "fold",
    "identity_candidates",
    "is_bare_file_name",
    "is_identifier_like",
    "mention_candidates",
    "occurs_on_boundaries",
    "region_key",
    "select_regions",
    "stake_line",
    "verbatim_identifier",
]

#: The shortest spelling a cheap rung reads as an identifier.
MIN_IDENTIFIER_LENGTH = 3
#: The characters that make a spelling identifier-like.
_IDENTIFIER_CHARS = frozenset("./_#:")
#: The longest spelling, in words, the mention scan looks up.
MAX_NAME_WORDS = 10
#: The shortest folded spelling the mention scan looks up.
MIN_NAME_CHARS = 3
#: Characters stripped from either end of a text token before lookup (full
#: stops come off the end only), as the suggested-subject scan strips them.
_STRIP = "\"'`()[]{},;:!?*“”‘’"
_BARE_FILE = re.compile(r"^[^/\\\s]+\.[A-Za-z][A-Za-z0-9]{0,7}$")
_WORD_START_CAPITAL = re.compile(r"^[A-Z]")

#: The rule's digest: a change to the length, the characters or the shapes is
#: a new version of every rung that reads it.
IDENTIFIER_RULE = hashlib.sha256(
    "\x1f".join(
        [str(MIN_IDENTIFIER_LENGTH), "".join(sorted(_IDENTIFIER_CHARS)), _BARE_FILE.pattern, "v1"]
    ).encode()
).hexdigest()[:12]


def fold(spelling: str) -> str:
    """A spelling as the alias index compares it: runs of space collapsed, then lowered."""
    return " ".join(spelling.split()).lower()


def is_identifier_like(spelling: str) -> bool:
    """Whether a spelling is shaped like an identifier."""
    text = " ".join(spelling.split())
    if len(text) < MIN_IDENTIFIER_LENGTH:
        return False
    if any(ch.isdigit() for ch in text) or any(ch in _IDENTIFIER_CHARS for ch in text):
        return True
    words = text.split(" ")
    if any(any(ch.isupper() for ch in word[1:]) for word in words):
        return True
    return len(words) >= 2 and any(_WORD_START_CAPITAL.match(word) for word in words)


def is_bare_file_name(spelling: str) -> bool:
    """A file name with an extension and no directory, which many projects each have one of."""
    return bool(_BARE_FILE.match(spelling.strip()))


@dataclass(frozen=True)
class SubjectSide:
    """One subject as the stitch questions see it."""

    subject_id: str
    spellings: tuple[str, ...]
    """The canonical name first, then the aliases, as stored."""
    refs: tuple[tuple[str, str], ...] = ()
    """``(namespace, id)`` of each external reference."""

    @property
    def name(self) -> str:
        """The canonical name."""
        return self.spellings[0]

    @property
    def keys(self) -> frozenset[str]:
        """Every folded spelling."""
        return frozenset(fold(s) for s in self.spellings if s.strip())

    @property
    def identity_text(self) -> str:
        """The text the ledger hashes for this subject: its folded name, then its other keys sorted.

        A subject's verdicts are keyed on what the questions read of it, so a
        rename or a new alias is a new candidate.
        """
        name = fold(self.name)
        rest = sorted(self.keys - {name})
        return " | ".join([name, *rest])


@dataclass(frozen=True)
class IdentityInput:
    """A stranded subject and a main-body subject that share a folded spelling."""

    stranded: SubjectSide
    main: SubjectSide

    @property
    def shared(self) -> tuple[str, ...]:
        """Every spelling, from either side, whose folded form both sides carry."""
        common = self.stranded.keys & self.main.keys
        seen: dict[str, None] = {}
        for spelling in (*self.stranded.spellings, *self.main.spellings):
            if fold(spelling) in common:
                seen.setdefault(spelling, None)
        return tuple(seen)


@dataclass(frozen=True)
class MentionInput:
    """A belief on a stranded subject and a main-body subject one of whose spellings it contains."""

    belief_id: str
    content: str
    subject: SubjectSide
    matched: str
    """The spelling of ``subject`` the scan found in ``content``."""


def external_ref_conflict(item: IdentityInput) -> SubjectVerdict:
    """``NO`` when the two subjects carry different ids from one authority."""
    mine: dict[str, set[str]] = {}
    for namespace, ident in item.stranded.refs:
        mine.setdefault(namespace, set()).add(ident)
    theirs: dict[str, set[str]] = {}
    for namespace, ident in item.main.refs:
        theirs.setdefault(namespace, set()).add(ident)
    for namespace, ids in mine.items():
        other = theirs.get(namespace)
        if other and not ids & other:
            return SubjectVerdict.NO
    return SubjectVerdict.ABSTAIN


def alias_collision(item: IdentityInput) -> SubjectVerdict:
    """``YES`` when a shared spelling is identifier-like and not a bare file name.

    A shared common word or bare file name is as likely two things as one, so
    the rung leaves it to the model rung.
    """
    for spelling in item.shared:
        if is_identifier_like(spelling) and not is_bare_file_name(spelling):
            return SubjectVerdict.YES
    return SubjectVerdict.ABSTAIN


def occurs_on_boundaries(text: str, spelling: str) -> bool:
    """Whether ``spelling`` occurs in ``text``, ignoring case, between non-word characters."""
    needle = " ".join(spelling.split())
    if not needle:
        return False
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(w) for w in needle.split(" ")) + r"(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def verbatim_identifier(item: MentionInput) -> SubjectVerdict:
    """``YES`` when an identifier-like spelling of the subject occurs in the belief's text."""
    if is_identifier_like(item.matched) and occurs_on_boundaries(item.content, item.matched):
        return SubjectVerdict.YES
    return SubjectVerdict.ABSTAIN


# ---------------------------------------------------------------------------
# Regions and candidates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrandedRegion:
    """An island or an outermost pendant region."""

    subjects: tuple[str, ...]
    beliefs: int
    held_by: tuple[str, ...] = ()
    """The load-bearing beliefs that hold it on, outermost first; empty for an island."""

    @property
    def key(self) -> str:
        """The region's name from night to night: its smallest subject id."""
        return region_key(self.subjects)

    @property
    def island(self) -> bool:
        """Whether nothing holds it on."""
        return not self.held_by


def region_key(subjects: Iterable[str]) -> str:
    """A region's key: the smallest of its subject ids."""
    return min(subjects)


def identity_candidates(
    regions: Sequence[StrandedRegion],
    sides: Mapping[str, SubjectSide],
    main_body: Collection[str],
) -> list[tuple[str, IdentityInput]]:
    """Each stranded subject paired with every main-body subject sharing a folded spelling.

    Returned with the region's key, region by region in the order given, and
    within a region by subject id and then main-body subject id.
    """
    index: dict[str, set[str]] = {}
    for sid in main_body:
        side = sides.get(sid)
        if side is None:
            continue
        for key in side.keys:
            index.setdefault(key, set()).add(sid)
    out: list[tuple[str, IdentityInput]] = []
    for region in regions:
        for sid in sorted(region.subjects):
            side = sides.get(sid)
            if side is None:
                continue
            targets: set[str] = set()
            for key in side.keys:
                targets |= index.get(key, set())
            for tid in sorted(targets - {sid}):
                out.append((region.key, IdentityInput(stranded=side, main=sides[tid])))
    return out


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for raw in text.split():
        token, previous = raw, None
        while token != previous:
            previous = token
            token = token.strip(_STRIP).rstrip(".")
        if token:
            out.append(token)
    return out


@dataclass
class NameIndex:
    """The main body's spellings, folded, for one scan of many texts."""

    spellings: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    """Folded spelling to ``(subject id, spelling)``, each subject once per key."""
    max_words: int = 1

    @classmethod
    def build(cls, sides: Iterable[SubjectSide]) -> NameIndex:
        """Index every spelling of every side of at least :data:`MIN_NAME_CHARS` characters."""
        index = cls()
        for side in sides:
            for spelling in side.spellings:
                key = fold(" ".join(_tokens(spelling)))
                if len(key) < MIN_NAME_CHARS:
                    continue
                words = key.count(" ") + 1
                if words > MAX_NAME_WORDS:
                    continue
                entries = index.spellings.setdefault(key, [])
                if all(sid != side.subject_id for sid, _ in entries):
                    entries.append((side.subject_id, spelling))
                index.max_words = max(index.max_words, words)
        return index

    def scan(self, text: str) -> dict[str, str]:
        """Each indexed subject a run of the text's tokens spells, with the spelling found.

        Longer runs are tried first, so a subject found under ``Claude Code``
        keeps that spelling over a shorter one.
        """
        tokens = [fold(t) for t in _tokens(text)]
        found: dict[str, str] = {}
        for n in range(min(self.max_words, len(tokens)), 0, -1):
            for i in range(len(tokens) - n + 1):
                key = " ".join(tokens[i : i + n])
                for sid, spelling in self.spellings.get(key, ()):
                    found.setdefault(sid, spelling)
        return found


def mention_candidates(
    regions: Sequence[StrandedRegion],
    beliefs: Mapping[str, Sequence[tuple[str, str, Collection[str]]]],
    index: NameIndex,
    sides: Mapping[str, SubjectSide],
) -> list[tuple[str, MentionInput]]:
    """Each region belief paired with every main-body subject it spells and does not link.

    ``beliefs`` maps a region's key to its beliefs as ``(id, content,
    subject ids)``, the holders left out. Returned with the region's key, in
    the order given, and within a belief by subject id.
    """
    out: list[tuple[str, MentionInput]] = []
    for region in regions:
        for belief_id, content, linked in beliefs.get(region.key, ()):
            found = index.scan(content)
            for sid in sorted(found):
                if sid in linked:
                    continue
                out.append(
                    (
                        region.key,
                        MentionInput(
                            belief_id=belief_id,
                            content=content,
                            subject=sides[sid],
                            matched=found[sid],
                        ),
                    )
                )
    return out


def select_regions(sizes: Mapping[str, int], carded: Collection[str], max_cards: int) -> list[str]:
    """Which regions with an admitted ``YES`` get a card tonight.

    ``sizes`` holds each such region's size. A region carded last run keeps
    its card; up to ``max_cards`` new regions join, largest first, ties on the
    key. Returned largest first.
    """
    order = sorted(sizes, key=lambda k: (-sizes[k], k))
    kept = [k for k in order if k in carded]
    new = [k for k in order if k not in carded][: max(max_cards, 0)]
    chosen = set(kept) | set(new)
    return [k for k in order if k in chosen]


def stake_line(subjects: int, beliefs: int, run_date: str) -> str:
    """The retire or merge card's line about a belief that alone holds on a carded region (§7)."""
    return (
        f"This claim alone joins {beliefs:,} belief{'s' if beliefs != 1 else ''} on "
        f"{subjects:,} subject{'s' if subjects != 1 else ''} to the main body; the stitch "
        f"card for them offers a link (graph of {run_date})."
    )
