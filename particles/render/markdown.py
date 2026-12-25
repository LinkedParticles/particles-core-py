# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Markdown Bridge renderer — renders particles and lint reports as Obsidian-compatible
callout blocks (§C.5).

Callout format:
  > [!type] Title
  > Body line 1
  > Body line 2

Also exposes :func:`atomic_write_text`, a shared utility every exporter
should use when writing into operator-visible directories.

Layering: this is a **Client-layer rendering utility** —
pure functions over Pydantic models plus filesystem-safe write/slug helpers,
with no store or graph. It lives in ``particles.render`` so both the Engine
*reasoning* layer (``operations`` — digest, inbox, lint) and the Engine
*output* layer (``exporters``) can depend on it **downward**. It used to live
under ``particles.exporters``, which made ``operations`` import ``exporters``
(an upward dependency / package cycle). ``particles.exporters.markdown`` is now
a back-compat shim re-exporting this module.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import secrets
import stat
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from particles.core.schema import (
    ContestedBadge,
    ContestednessReading,
    LintFinding,
    LintReport,
    ObserverScopeNote,
    Particle,
    RelationType,
    StancePosition,
    Subject,
)
from particles.core.status import Status
from particles.extraction.polarity import is_non_asserted
from particles.render.escape import (
    identifier,
    md_code_span,
    md_link_label,
    md_text,
    prose_text,
    synthesized_prose,
    without_format_chars,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Projected-region sentinels (hoisted here).
#
# The sentinel pair delimits a machine-owned region spliced into a file other
# writers own (README architecture, MEMORY.md memory-index). The format
# strings and parse regexes live in this Client-layer module — not in
# ``operations/projection`` — so both the Engine-side renderer
# (``operations.projection.project``) and the harvest-side strip
# (``api/cli/_claude_code.filter_memory_file_for_deposit``) import them
# DOWNWARD, never sideways (belt 1).
# ---------------------------------------------------------------------------

#: Format strings for the block-splice sentinels. The BEGIN
#: sentinel names the region *and* the manifest that drives it, so a reader of
#: the raw Markdown can find the source; the END sentinel names only the
#: region. HTML comments so the boundary is invisible in rendered Markdown.
PROJECTED_BEGIN_TMPL = "<!-- BEGIN PROJECTED: {region} (manifest: {manifest}) -->"
PROJECTED_END_TMPL = "<!-- END PROJECTED: {region} -->"

#: Matches an open sentinel for a *named* region, capturing the manifest path
#: so a re-splice can preserve it. Tolerant of surrounding whitespace inside
#: the comment so a hand-tidied file still parses.
PROJECTED_BEGIN_RE_TMPL = (
    r"<!--\s*BEGIN PROJECTED:\s*{region}\s*\(manifest:\s*(?P<manifest>[^)]*?)\s*\)\s*-->"
)
PROJECTED_END_RE_TMPL = r"<!--\s*END PROJECTED:\s*{region}\s*-->"

#: Matches any BEGIN or END sentinel, of any region: text a renderer is about
#: to splice must carry none (security review D14).
PROJECTED_SENTINEL_RE = re.compile(r"<!--\s*(?:BEGIN|END) PROJECTED:")


def neutralize_comment_delimiters(text: str) -> str:
    """``text`` with HTML comment delimiters escaped, so it cannot open or close one.

    Belief text rendered into a projected region must not be able to write a
    sentinel: a belief carrying ``<!-- END PROJECTED: memory-index -->`` would
    close the region early, leave its own tail outside it, and the next harvest
    would read that tail as the owner's own words (security review D14). The
    escaped form reads the same in rendered Markdown.
    """
    return text.replace("<!--", "&lt;!--").replace("-->", "--&gt;")


# The neutralizers live in the one escaping module (security review 2026-10-28-1,
# O1, O2); these names stay for the callers and tests that import them here.
neutralize_inline_markdown = md_text
neutralize_synthesized_prose = synthesized_prose
neutralize_link_label = md_link_label


#: Matches *any* BEGIN sentinel, capturing the region name — the harvest-side
#: strip must find every projected region without knowing their names.
_ANY_PROJECTED_BEGIN_RE = re.compile(
    r"<!--\s*BEGIN PROJECTED:\s*(?P<region>[^\s(]+)\s*\(manifest:\s*(?P<manifest>[^)]*?)\s*\)\s*-->"
)


@dataclass(frozen=True)
class ProjectedRegion:
    """One ``BEGIN/END PROJECTED`` region located in a host file's text."""

    region: str
    """The region name from the BEGIN sentinel (e.g. ``memory-index``)."""
    manifest: str
    """The manifest attribution captured from the BEGIN sentinel."""
    body: str
    """The text strictly between the sentinel lines (own newlines trimmed)."""
    start: int
    """Offset of the BEGIN sentinel's first character in the host text."""
    end: int
    """Offset one past the END sentinel's last character in the host text."""


def find_projected_regions(text: str) -> list[ProjectedRegion]:
    """Locate every well-formed ``BEGIN/END PROJECTED`` region in ``text``.

    A BEGIN sentinel whose region has no matching END *after* it is skipped —
    a structurally damaged pair is never treated as a region (the caller's
    splice path raises ``SpliceError`` for that; the harvest-side strip leaves
    the damaged text untouched rather than guess at its extent).
    """
    regions: list[ProjectedRegion] = []
    for begin in _ANY_PROJECTED_BEGIN_RE.finditer(text):
        name = begin.group("region")
        end_re = re.compile(PROJECTED_END_RE_TMPL.format(region=re.escape(name)))
        end = end_re.search(text, begin.end())
        if end is None:
            continue
        regions.append(
            ProjectedRegion(
                region=name,
                manifest=begin.group("manifest"),
                body=text[begin.end() : end.start()].strip("\n"),
                start=begin.start(),
                end=end.end(),
            )
        )
    return regions


def strip_projected_regions_for_deposit(text: str, snapshot_bodies: Mapping[str, str]) -> str:
    """Remove PRISTINE projected regions from a memory file before deposit (§2/§6).

    The corpus must never contain the store's own rendered output (belt 1 of
    the round-trip contract), so a region whose body still matches its render
    snapshot (``snapshot_bodies[region]``, newline-normalised) is removed
    wholesale — sentinels and body. A **dirtied** region (body ≠ snapshot, or
    no snapshot known) is, by definition, human/agent signal: its *body* is
    kept — deposited as ordinarily-authored input for the §6.6 ladder — and
    only the sentinel comment lines are dropped. Structurally damaged pairs
    (BEGIN without END) are left untouched.

    A region followed by a second END sentinel of its own name, before the next
    BEGIN, is damaged the other way: something wrote an END inside the region,
    and the text up to the last END was rendered, not authored. Nothing from
    BEGIN through that last END is deposited (security review D14).
    """
    regions = find_projected_regions(text)
    if not regions:
        return text
    out: list[str] = []
    cursor = 0
    for i, region in enumerate(regions):
        if region.start < cursor:
            continue  # inside a damaged span already dropped
        out.append(text[cursor : region.start])
        limit = regions[i + 1].start if i + 1 < len(regions) else len(text)
        end_re = re.compile(PROJECTED_END_RE_TMPL.format(region=re.escape(region.region)))
        extra = list(end_re.finditer(text, region.end, limit))
        if extra:
            log.warning(
                "projected region %r carries %d extra END sentinel(s); "
                "nothing from it is deposited",
                region.region,
                len(extra),
            )
            cursor = extra[-1].end()
            continue
        snapshot = snapshot_bodies.get(region.region)
        pristine = snapshot is not None and region.body.strip("\n") == snapshot.strip("\n")
        if not pristine and region.body:
            out.append(region.body + "\n")
        cursor = region.end
    out.append(text[cursor:])
    stripped = "".join(out)
    # Collapse the blank-line runs a region removal leaves behind.
    stripped = re.sub(r"\n{3,}", "\n\n", stripped)
    return stripped


def insert_projected_region_at_top(text: str, region: str, manifest: str) -> str:
    """Insert an empty sentinel pair at the top of ``text``, preserving all content below.

    The init-time seeding: the region sits at the top of the file
    so the ranked view always lands inside the harness's load window. Existing
    content (byte-for-byte) follows after one blank line. The caller is
    responsible for not calling this when the region already exists.
    """
    pair = (
        PROJECTED_BEGIN_TMPL.format(region=region, manifest=manifest)
        + "\n"
        + PROJECTED_END_TMPL.format(region=region)
        + "\n"
    )
    remainder = text.lstrip("\n")
    return pair + ("\n" + remainder if remainder else "")


def exclude_non_asserted(
    particles: list[Particle], options: Mapping[str, object]
) -> list[Particle]:
    """Drop non-asserted particles (cap. 1) from a one-way export set.

    Returns ``particles`` unchanged when ``options['include_non_asserted']`` is
    truthy; otherwise filters out ``DECLINED`` / ``HYPOTHETICAL`` particles — a
    document's rejected / superseded / deferred / counterfactual prose, which is
    off the default factual surface. Shared by the projection exporters
    (Obsidian / Logseq / wiki / Anki / JSONL) so the ``--include-non-asserted``
    opt-in behaves identically across them. The round-trippable *interchange*
    export does NOT call this — it must preserve every particle (polarity rides
    on ``properties`` and survives the round-trip).
    """
    if bool(options.get("include_non_asserted", False)):
        return particles
    return [p for p in particles if not is_non_asserted(p.properties)]


# ---------------------------------------------------------------------------
# Filesystem-safe subject slug — shared across every exporter that writes
# one file per Subject so that the GitHub-author / Reddit-user nesting
# is consistent across Obsidian / Wiki / future Logseq exporters.
# ---------------------------------------------------------------------------

_INVALID_FS_CHARS = re.compile(r'[\\/:*?"<>|]+')
_WHITESPACE_RUN = re.compile(r"\s+")

# Windows reserved device names — illegal as a filename stem regardless of
# extension (``CON``, ``CON.md``, … all fail). Subject canonical names are
# LLM-extracted from untrusted documents, so a hostile or accidental "NUL"
# could otherwise become an unwritable export file on a Windows vault.
_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def sanitize_filename(name: str) -> str:
    """Filesystem-safe filename (no extension), preserving dashes.

    Invalid filesystem chars are replaced with a dash; runs of whitespace
    are collapsed to a single space. Single dashes (e.g. date ranges
    like ``1948-1950``) are preserved so that ``[[wiki-links]]`` resolve
    to the actual filename.

    Subject canonical names are LLM-extracted from untrusted documents, so
    this also hardens three robustness edges (no directory escape is
    possible — path separators are already neutralised above — these are
    defence-in-depth): a ``..`` path token is replaced with a dash, leading
    dots are stripped (no hidden ``.foo`` / bare ``.`` / ``..`` files), and
    a Windows reserved device-name stem (``CON``, ``NUL``, ``COM1`` …) is
    prefixed with a dash so the export file stays writable on every OS.

    Invisible format characters are dropped, so a bidirectional override
    cannot make a name display with another word order or extension, and a
    name longer than :data:`_FILENAME_MAX_BYTES` UTF-8 bytes is cut on a
    character boundary and given a short hash of the whole name, so it still
    fits a file name (255 bytes on APFS, ext4 and NTFS) with its extension and
    two long names that share a prefix stay distinct (security review
    2026-10-28-2, AA29, AA34).
    """
    # A backtick in a link to the file would open a code span (RC17).
    cleaned = _INVALID_FS_CHARS.sub("-", without_format_chars(name).replace("`", "'"))
    cleaned = _WHITESPACE_RUN.sub(" ", cleaned).strip()
    cleaned = cleaned.replace("..", "-").lstrip(".")
    if cleaned.split(".", 1)[0].upper() in _RESERVED_NAMES:
        cleaned = f"-{cleaned}"
    if len(cleaned.encode("utf-8")) > _FILENAME_MAX_BYTES:
        digest = hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()[:8]
        head = truncate_utf8(cleaned, _FILENAME_MAX_BYTES - len(digest) - 1).rstrip("-. ")
        cleaned = f"{head}-{digest}"
    return cleaned or "unnamed"


#: The longest file-name stem :func:`sanitize_filename` writes, in UTF-8
#: bytes: room under the common 255-byte limit for an extension, a
#: disambiguation suffix and the hidden temporary name an atomic write uses.
_FILENAME_MAX_BYTES = 200


def truncate_utf8(text: str, max_bytes: int) -> str:
    """The longest prefix of ``text`` whose UTF-8 encoding fits ``max_bytes``."""
    encoded = text.encode("utf-8", "surrogatepass")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", "ignore")


def _sanitize_shard_tail(remainder: str) -> str:
    """Sanitise the user-controlled tail of a sharded subject slug, per segment.

    The ``reddit.com/`` / ``github.com/`` shards prepend a fixed prefix to an
    LLM-extracted remainder (``u/spez`` → ``reddit.com/u/spez``). That
    remainder is **untrusted** — a Subject ``canonical_name`` is extracted from
    deposited documents and validated only for ``min_length=1`` — so each
    ``/``-separated segment is routed through :func:`sanitize_filename`
    (collapsing ``..`` to a dash and dashing out any embedded separators)
    before being re-joined. Legitimate names keep their nesting
    (``u/spez`` → ``u/spez``, ``login`` → ``login``); a poisoned
    ``u/../../../evil`` is flattened to ``u/-/-/-/evil`` and can no longer
    escape the export directory. Empty segments (leading / doubled slashes)
    are dropped; an all-empty remainder degrades to ``unnamed``.
    """
    segments = [sanitize_filename(seg) for seg in remainder.split("/") if seg]
    return "/".join(segments) or "unnamed"


def subject_slug(canonical_name: str) -> str:
    """Map a canonical subject name to its vault path (no extension).

    Reddit users (``u/…``) and subreddits (``r/…``) nest under
    ``reddit.com/``. GitHub authors (``github:login``) nest under
    ``github.com/``. All other names go through :func:`sanitize_filename`
    for filesystem safety.

    The ``reddit.com/`` / ``github.com/`` prefix is a fixed shard; the
    user-controlled remainder is sanitised per path-segment by
    :func:`_sanitize_shard_tail` so a poisoned ``canonical_name`` such as
    ``github:../../../../etc/cron.d/x`` cannot ``..``-escape the export
    directory (those segments previously bypassed :func:`sanitize_filename`
    entirely). The disambiguation call site re-slugs ``"{name} ({qualifier})"``
    through this same function, so it inherits the same protection.

    This is the **single source of truth** for subject → path mapping
    across exporters. Every exporter that writes one file per Subject
    must use this helper so an operator who exports the same store via
    two exporters gets identical paths (no ``github.com/foo.md`` in one
    vault and ``github-foo.md`` in another).
    """
    if canonical_name.startswith(("u/", "r/")):
        return f"reddit.com/{_sanitize_shard_tail(canonical_name)}"
    if canonical_name.startswith("github:"):
        return f"github.com/{_sanitize_shard_tail(canonical_name[len('github:') :])}"
    return sanitize_filename(canonical_name)


# ---------------------------------------------------------------------------
# Subject-name disambiguation — shared across every Markdown
# exporter that writes one file per Subject. Two distinct Subjects can
# legitimately share a canonical_name (e.g. "Prometheus" the software vs
# the Greek Titan, two distinct Wikidata QIDs). Without disambiguation
# they collide on one filename and the last writer silently overwrites
# the rest. The convention: when ≥2 Subjects share a base slug, each gets
# a parenthetical qualifier appended to its *display name*, Wikipedia
# style ("Prometheus (software)"). Exporters feed the disambiguated
# display name through their own slug / link machinery, so the same
# convention works for filename-keyed links (Obsidian, Wiki) and
# name-keyed links (Logseq). A `(disambiguation)` note is emitted per
# collision group.
# ---------------------------------------------------------------------------


def _class_qualifier(subject: Subject) -> str:
    """Tier 1: the subject's ontology class, namespace prefix stripped.

    A Wikidata class (``wd:Q5``) is an opaque item id, never a
    readable qualifier, so it falls through to the description tier.
    """
    if not subject.subject_class or subject.subject_class.startswith("wd:"):
        return ""
    return subject.subject_class.split(":", 1)[-1].strip()


def _desc_qualifier(subject: Subject) -> str:
    """Tier 2: a short readable qualifier distilled from the description.

    Wikidata glosses are category-shaped, so the most distinctive token is
    usually the trailing noun of the pre-comma head:
    "event monitoring and alerting *software*" → ``software``,
    "genus of the order *Lepidoptera*" → ``Lepidoptera``,
    "*Titan*, culture hero, …" → ``Titan``. Prefer that single trailing
    token when it is a clean word (alphabetic, length >= 3); otherwise
    fall back to the leading phrase (pre-comma, capped to 6 words / 48
    chars) so noisy glosses like "American politician (born 1947)" still
    yield a deterministic, filename-safe qualifier.

    The cascade's distinctness guard in :func:`_choose_qualifiers` still
    applies: if two members of a collision group distil to the same token
    (e.g. both "… software"), this tier is rejected and the next tier
    (external-id) is tried.
    """
    if not subject.description:
        return ""
    phrase = _WHITESPACE_RUN.sub(" ", subject.description.split(",", 1)[0]).strip()
    if not phrase:
        return ""
    words = phrase.split(" ")
    last = words[-1]
    if last.isalpha() and len(last) >= 3:
        return last
    capped = " ".join(words[:6])
    if len(capped) > 48:
        capped = capped[:48].rstrip()
    return capped


def _extid_qualifier(subject: Subject) -> str:
    """Tier 3: the highest-confidence external reference (e.g. "wikidata Q83160")."""
    if not subject.external_ids:
        return ""
    ref = sorted(
        subject.external_ids,
        key=lambda r: (-(r.confidence or 0.0), r.namespace, r.id),
    )[0]
    return f"{ref.namespace} {ref.id}"


def _id_qualifier(subject: Subject) -> str:
    """Tier 4: a short subject-id prefix — always unique, the terminal fallback."""
    return f"id {subject.id[:8]}"


_QUALIFIER_TIERS = (_class_qualifier, _desc_qualifier, _extid_qualifier, _id_qualifier)


def _choose_qualifiers(members: list[Subject]) -> dict[str, str]:
    """Pick a qualifier per subject from the first cascade tier that makes
    the whole colliding group distinct."""
    for tier in _QUALIFIER_TIERS:
        quals = {s.id: tier(s) for s in members}
        vals = list(quals.values())
        if not all(vals) or len(set(vals)) != len(vals):
            continue
        # The chosen qualifiers must also yield distinct slugs (sanitize
        # can collapse otherwise-distinct strings).
        slugs = {subject_slug(f"{s.canonical_name} ({quals[s.id]})").lower() for s in members}
        if len(slugs) == len(members):
            return quals
    # _id_qualifier is guaranteed unique + slug-safe, so this is unreachable
    # in practice; kept as an explicit terminal for total correctness.
    return {s.id: _id_qualifier(s) for s in members}


@dataclass(frozen=True)
class DisambiguationGroup:
    """One set of Subjects whose canonical names collided on a base slug."""

    base_name: str
    """Display name for the bare collision (the shared canonical_name)."""
    base_slug: str
    """The colliding base slug, e.g. ``Prometheus``."""
    member_ids: tuple[str, ...]
    """Subject ids in the group, sorted for deterministic output."""


@dataclass(frozen=True)
class SubjectNaming:
    """Per-export disambiguation map.

    Built once from the full Subject set via :func:`build_subject_naming`.
    ``display_name(subject)`` returns the canonical name for unique
    subjects and the qualified name (``"Prometheus (software)"``) for
    members of a collision group. Exporters route that display name
    through their own slug/link helpers.
    """

    display_by_id: Mapping[str, str]
    qualifier_by_id: Mapping[str, str]
    groups: tuple[DisambiguationGroup, ...] = field(default_factory=tuple)

    def display_name(self, subject: Subject) -> str:
        """Disambiguated display name for ``subject`` (canonical if unique)."""
        return self.display_by_id.get(subject.id, subject.canonical_name)

    @property
    def has_collisions(self) -> bool:
        return bool(self.groups)


def disambiguation_name(base_name: str) -> str:
    """Wikipedia-style name for a collision group's disambiguation note."""
    return f"{base_name} (disambiguation)"


def build_subject_naming(subjects: Iterable[Subject]) -> SubjectNaming:
    """Compute the disambiguated display name for every Subject.

    Subjects whose ``subject_slug(canonical_name)`` is unique keep their
    bare canonical name. When ≥2 share a base slug, each gets a
    parenthetical qualifier chosen by the cascade in
    :func:`_choose_qualifiers`.
    """
    subjects = list(subjects)
    groups: dict[str, list[Subject]] = defaultdict(list)
    for s in subjects:
        groups[subject_slug(s.canonical_name).lower()].append(s)

    display_by_id: dict[str, str] = {}
    qualifier_by_id: dict[str, str] = {}
    collision_groups: list[DisambiguationGroup] = []

    for base_slug, members in groups.items():
        if len(members) < 2:
            s = members[0]
            display_by_id[s.id] = s.canonical_name
            qualifier_by_id[s.id] = ""
            continue
        quals = _choose_qualifiers(members)
        for s in members:
            qualifier_by_id[s.id] = quals[s.id]
            display_by_id[s.id] = f"{s.canonical_name} ({quals[s.id]})"
        # The bare name for the group: when names are identical (the
        # common case) any member's canonical_name works; pick the
        # lexicographically-first for determinism when they differ
        # (distinct names that merely sanitized to the same slug).
        base_name = sorted(s.canonical_name for s in members)[0]
        collision_groups.append(
            DisambiguationGroup(
                base_name=base_name,
                base_slug=base_slug,
                member_ids=tuple(sorted(s.id for s in members)),
            )
        )

    return SubjectNaming(
        display_by_id=display_by_id,
        qualifier_by_id=qualifier_by_id,
        groups=tuple(sorted(collision_groups, key=lambda g: g.base_slug)),
    )


# per-NARRATIVE note naming. A NARRATIVE has a one-sentence *label*
# (its ``content``), not a canonical name, so this is a simpler sibling of
# ``build_subject_naming``: slug the label (truncated to a sane length), and on
# collision append the narrative's short id. The id suffix is the only qualifier
# tier and always disambiguates.
_NARRATIVE_SLUG_MAXLEN = 80
#: The same cap in UTF-8 bytes, so a label of multi-byte characters still
#: leaves room for the ``Narratives___`` prefix, an id suffix and the
#: extension within a file name (security review 2026-10-28-2, AA29).
_NARRATIVE_SLUG_MAXBYTES = 120


def build_narrative_naming(narratives: Iterable[Particle]) -> dict[str, str]:
    """Map each NARRATIVE id to a unique leaf slug for its vault note.

    Returns ``{narrative_id: slug}`` — the leaf filename without extension or the
    ``Narratives/`` directory prefix (the caller adds those). Colliding label
    slugs are disambiguated by appending the narrative's eight-char id.
    """
    narratives = list(narratives)
    base: dict[str, str] = {}
    for n in narratives:
        slug = subject_slug((n.content or "narrative").strip())[:_NARRATIVE_SLUG_MAXLEN]
        slug = truncate_utf8(slug, _NARRATIVE_SLUG_MAXBYTES)
        base[n.id] = slug.rstrip("-. ") or "narrative"
    counts: dict[str, int] = defaultdict(int)
    for slug in base.values():
        counts[slug] += 1
    result: dict[str, str] = {}
    for n in narratives:
        slug = base[n.id]
        result[n.id] = slug if counts[slug] == 1 else f"{slug}-{n.id[:8]}"
    return result


def narrative_as_subject(narrative: Particle) -> Subject:
    """Adapt a NARRATIVE to the ``Subject`` shape the render engine expects.

    The label becomes the title; the narrative id becomes the synthesis-cache
    key — a distinct id space from real Subjects. Shared by
    every prose exporter that emits per-narrative notes (Obsidian, Logseq, Wiki).
    """
    return Subject(
        id=narrative.id,
        canonical_name=narrative.content or "Narrative",
        asserted_by=narrative.asserted_by,
    )


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write ``content`` to ``path`` atomically (write-then-rename).

    The default ``Path.write_text`` opens with ``O_WRONLY|O_CREAT|O_TRUNC``
    — i.e. it *first truncates the file to zero bytes* and then writes
    the new content. iCloud / OneDrive / Dropbox sync daemons observe
    the truncate as one filesystem event and the subsequent write(s) as
    others, and resolve the conflict by leaving the original file in
    place and creating a sibling ``"subject 2.md"``. This breaks vault
    hygiene on every export.

    The fix is the standard POSIX atomic-rename idiom: write into a
    hidden tempfile sibling of the target, then ``os.replace`` it onto
    the target. ``os.replace`` is a single rename(2) syscall, atomic at
    the inode level, and cloud sync daemons see it as one event
    (replacement of the file). Same disk = same filesystem = the rename
    cannot cross a filesystem boundary and become a copy.

    The hidden tempfile keeps sync daemons from indexing it before the
    rename. Its name carries 64 random bits, so it is
    unpredictable and it is opened ``O_CREAT | O_EXCL``: a symlink planted
    at a guessable sibling name can neither redirect the write nor be
    renamed onto the target (security review D35). The file takes the
    target's permission bits when the target exists, else ``0o644`` less the
    process umask, so a private umask keeps a new file private. The
    target directory is created if missing. A link at ``path`` itself is
    replaced by the file, never written through.
    """
    atomic_write_bytes(path, content.encode(encoding))


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """:func:`atomic_write_text` for content that is already bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing = path.lstat()
    except FileNotFoundError:
        existing = None
    tmp = path.with_name(f".{path.name[:100]}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    # Windows opens a descriptor in text mode without this, and would write CRLF.
    flags |= getattr(os, "O_BINARY", 0)
    fd = os.open(tmp, flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
        if existing is not None and stat.S_ISREG(existing.st_mode):
            os.chmod(tmp, stat.S_IMODE(existing.st_mode))
        os.replace(tmp, path)
    except BaseException:
        # Best-effort cleanup of the tempfile if anything between
        # the write and the replace blew up.
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise


def is_within_directory(directory: Path, path: Path) -> bool:
    """Whether ``path`` resolves to a location inside ``directory`` (containment guard).

    Defence-in-depth for the one-file-per-subject exporters: their write
    targets derive from :func:`subject_slug`, which slugs an LLM-extracted
    ``canonical_name`` (untrusted — sourced from deposited documents).
    :func:`subject_slug` already neutralises ``..`` / separators in the slug;
    this is an **independent** second gate every exporter applies right before
    writing, so a traversal that somehow survived slugging — or a symlinked
    output directory — still cannot land a write outside the export root. Both
    paths are fully :meth:`Path.resolve`\\d first so ``..`` segments and
    symlinks are collapsed before the comparison.
    """
    try:
        return path.resolve().is_relative_to(directory.resolve())
    except (OSError, ValueError):
        # A path that cannot even be resolved (e.g. a symlink loop) is, by
        # definition, not safely contained — fail closed.
        return False


#: Ownership ledger a one-file-per-subject exporter keeps at its export root:
#: the root-relative paths of every ``.md`` file its last run wrote.
EXPORT_MANIFEST_NAME = ".particles-export.json"

#: Append-only journal of files a run has written that its prior manifest did
#: not list. It is unioned into ownership on the next run, so an export killed
#: before it could save its manifest still owns what it wrote.
EXPORT_JOURNAL_NAME = ".particles-export.pending"


class ExportTargetNotOwnedError(ValueError):
    """An export target holds Markdown files the exporter did not write.

    Raised before anything is written, the first time an exporter is pointed
    at a populated directory, unless the caller passed ``force``. A
    ``ValueError`` so every surface reports it as a usage error.
    """


def prune_obsolete_markdown(
    directory: Path, written: set[Path], *, owned: set[Path], recursive: bool
) -> int:
    """Remove the ``.md`` files a previous export run wrote that this run did
    not, returning the count removed.

    Shared by every exporter that writes one-file-per-subject
    (Obsidian, Logseq, future flat-markdown exporters) so the
    "subject suppressed / renamed in DB but file lingers on disk"
    case is handled identically across them. Replaces the pre-0.42.4
    pattern of wiping the entire output directory before writing.

    Only paths in ``owned`` are candidates: the files the exporter provably
    wrote, from its manifest (see :class:`MarkdownExportLedger`). Before
    every ``.md`` under ``directory`` was a candidate, so pointing
    an export at a real vault deleted the user's own notes. A file not in
    ``owned`` is never touched, whatever its name.

    Paths are compared by :meth:`Path.resolve`. Each candidate must also
    resolve *inside* ``directory`` (via :func:`is_within_directory`), be a
    ``.md`` file and, with ``recursive=False``, sit directly in
    ``directory``, so a tampered manifest or a symlinked shard whose target
    lies outside the export root is skipped rather than followed.

    A subdirectory the prune emptied is removed (so old ``reddit.com/`` /
    ``github.com/`` shards disappear with their last child); a directory that
    was already empty, or that holds anything else, is left alone.
    """
    root = directory.resolve()
    resolved_written = {p.resolve() for p in written}
    files_pruned = 0
    emptied: set[Path] = set()
    for candidate in sorted({p.resolve() for p in owned} - resolved_written):
        if candidate.suffix != ".md" or not candidate.is_file():
            continue
        if not is_within_directory(root, candidate):
            continue
        if not recursive and candidate.parent != root:
            continue
        candidate.unlink()
        files_pruned += 1
        emptied.add(candidate.parent)
    # Children before parents, and never the export root itself.
    for d in sorted(emptied, key=lambda p: len(p.parts), reverse=True):
        while d != root and d.is_relative_to(root):
            if not d.is_dir() or any(d.iterdir()):
                break
            d.rmdir()
            d = d.parent
    return files_pruned


class MarkdownExportLedger:
    """Which ``.md`` files under an export target the exporter owns.

    A one-file-per-subject export prunes the notes of subjects that left its
    target set, and is pointed at directories users also write in (an
    Obsidian vault, a Logseq graph's ``pages/``). The ledger is what keeps
    the two apart. Ownership is the manifest at ``root`` naming every file
    the last run wrote, unioned with the journal of an interrupted run. An
    export written before the manifest existed is adopted through
    ``legacy_marker``, a predicate over a file's text, when no manifest is
    present.

    The lifecycle is :meth:`claim`, then :meth:`write` for every file, then
    :meth:`finish`, which prunes and saves the manifest.

    The manifest and the journal record the SHA-256 of every file written, and
    the prune deletes only a file whose bytes still match the recorded hash.
    A manifest entry with no hash (a version-1 manifest, an older journal line)
    is pruned only when ``legacy_marker`` recognises the file. A manifest
    planted in a shared or cloned vault therefore cannot make the user's own
    notes prunable, and a note the user edited after an export is kept
    (security review D34). :meth:`write` asks the same question before it
    overwrites: a file it does not own, or an owned one whose bytes are no
    longer what it recorded, is skipped and reported ``False`` unless
    ``force``. :meth:`claim`
    refuses a target that holds files it does not own and has never been
    exported to, unless ``force``.

    Nothing is written through a link found in the target: a note and the
    manifest replace a link at their path, the journal is opened without
    following one, and a ``scope`` or a note that resolves outside ``root`` is
    refused (security review 2026-12-23-1, completeness critic).
    """

    def __init__(
        self,
        root: Path,
        scope: Path,
        *,
        exporter: str,
        recursive: bool,
        force: bool,
        owned: set[Path],
        recorded: Mapping[Path, set[str]] | None = None,
        legacy_marker: Callable[[str], bool] | None = None,
    ) -> None:
        self.root = root
        self.scope = scope
        self.exporter = exporter
        self.recursive = recursive
        self.force = force
        self.owned = owned
        # Every digest an export recorded for a path. An interrupted run can
        # leave either the bytes it was replacing or the ones it wrote; an
        # empty set is an entry from before digests were recorded.
        self.recorded: dict[Path, set[str]] = dict(recorded or {})
        self.legacy_marker = legacy_marker
        self.written: set[Path] = set()
        self.written_hashes: dict[Path, str] = {}
        self.skipped: list[Path] = []

    @classmethod
    def claim(
        cls,
        root: Path,
        *,
        exporter: str,
        scope: Path | None = None,
        recursive: bool,
        force: bool = False,
        legacy_marker: Callable[[str], bool] | None = None,
    ) -> MarkdownExportLedger:
        """Load ownership for ``exporter`` at ``root`` and vet the target.

        ``scope`` is the directory whose ``.md`` files the exporter writes and
        prunes (default ``root``). Raises :class:`ExportTargetNotOwnedError`
        when the target has no manifest from this exporter, holds ``.md``
        files it does not own, and ``force`` is false. Writes nothing.
        """
        scope = scope if scope is not None else root
        if not is_within_directory(root, scope):
            raise ExportTargetNotOwnedError(
                f"{scope} is a link that leads outside {root}, so the {exporter} export "
                f"would write there. Replace it with a directory, or export to the "
                f"directory it names."
            )
        manifest = _read_export_manifest(root, exporter)
        journal = _read_export_journal(root)
        recorded: dict[Path, set[str]] = {}
        for p, digest in [*(manifest or {}).items(), *journal]:
            if _ownable(scope, p, recursive):
                recorded.setdefault(p, set()).update({digest} if digest else ())
        owned = set(recorded)
        present = _markdown_files(scope, recursive)
        if manifest is None and legacy_marker is not None:
            for path in present - owned:
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                if legacy_marker(text):
                    owned.add(path)
        foreign = sorted(present - owned)
        if foreign and manifest is None and not journal and not force:
            shown = ", ".join(str(p.relative_to(scope.resolve())) for p in foreign[:5])
            more = f" and {len(foreign) - 5} more" if len(foreign) > 5 else ""
            raise ExportTargetNotOwnedError(
                f"{scope} holds {len(foreign)} Markdown file(s) this {exporter} export "
                f"did not write ({shown}{more}). Export into an empty directory or a "
                f"folder of its own, or pass --force to export alongside them. The "
                f"export never deletes a file it did not write; with --force it "
                f"overwrites one whose path a note it writes takes."
            )
        return cls(
            root,
            scope,
            exporter=exporter,
            recursive=recursive,
            force=force,
            owned=owned,
            recorded=recorded,
            legacy_marker=legacy_marker,
        )

    def write(self, path: Path, content: str) -> bool:
        """Write ``path`` atomically unless it holds what this exporter did not write.

        Returns ``False``, and writes nothing, for a path outside the export
        root and, unless ``force``, for an existing file this run did not write
        that is not owned or was changed since it was exported.
        """
        resolved = path.resolve()
        if not is_within_directory(self.root, path) or not (
            self.force
            or not resolved.exists()
            or resolved in self.written
            or (
                resolved in self.owned
                and (self._still_as_written(resolved) or _holds(resolved, content))
            )
        ):
            self.skipped.append(resolved)
            return False
        self.record(path, content)
        try:
            atomic_write_text(path, content)
        except OSError as exc:
            # One note the filesystem refuses (a name it cannot hold) costs
            # only that note, never the rest of the export (security review
            # 2026-10-28-2, AA29).
            log.warning("could not write %s: %s", path.name, exc.strerror or type(exc).__name__)
            self.skipped.append(resolved)
            return False
        self.written.add(resolved)
        self.written_hashes[resolved] = _content_digest(content.encode("utf-8"))
        return True

    def unchanged(self) -> set[Path]:
        """The owned files that still hold what this exporter wrote."""
        return {p for p in self.owned if self._still_as_written(p)}

    def record(self, path: Path, content: str) -> None:
        """Journal that this export is about to write ``content`` at ``path``.

        Before the write, never after it: a run stopped between the two then
        leaves bytes a recorded digest names, not a note that looks edited by
        the user and is skipped from then on. The stale-link pass, which edits
        a note's frontmatter in place, records through this too.
        """
        resolved = path.resolve()
        digest = _content_digest(content.encode("utf-8"))
        known = self.recorded.setdefault(resolved, set())
        if digest not in known:
            _append_export_journal(self.root, resolved, digest)
            known.add(digest)

    def _still_as_written(self, path: Path) -> bool:
        """Whether ``path`` holds what this exporter recorded writing there."""
        try:
            data = path.read_bytes()
        except OSError:
            return False
        digests = self.recorded.get(path)
        if digests:
            return _content_digest(data) in digests
        if self.legacy_marker is None:
            return False
        try:
            return self.legacy_marker(data.decode("utf-8"))
        except UnicodeDecodeError:
            return False

    def finish(self) -> int:
        """Prune owned files this run did not write, save the manifest, clear
        the journal; return the number pruned."""
        prunable = {p for p in self.owned - self.written if self._still_as_written(p)}
        pruned = prune_obsolete_markdown(
            self.scope, self.written, owned=prunable, recursive=self.recursive
        )
        root = self.root.resolve()
        files = {
            p.relative_to(root).as_posix(): self.written_hashes[p] for p in sorted(self.written)
        }
        manifest = {"exporter": self.exporter, "version": 2, "files": files}
        atomic_write_text(self.root / EXPORT_MANIFEST_NAME, json.dumps(manifest, indent=1) + "\n")
        with contextlib.suppress(FileNotFoundError):
            (self.root / EXPORT_JOURNAL_NAME).unlink()
        return pruned


def _markdown_files(scope: Path, recursive: bool) -> set[Path]:
    if not scope.is_dir():
        return set()
    iterator = scope.rglob("*.md") if recursive else scope.glob("*.md")
    return {p.resolve() for p in iterator if p.is_file() and is_within_directory(scope, p)}


def _ownable(scope: Path, path: Path, recursive: bool) -> bool:
    """A manifest entry is honoured only for a ``.md`` path inside ``scope``."""
    if path.suffix != ".md" or not is_within_directory(scope, path):
        return False
    return recursive or path.parent == scope.resolve()


def _holds(path: Path, content: str) -> bool:
    try:
        return path.read_bytes() == content.encode("utf-8")
    except OSError:
        return False


def _content_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_export_manifest(root: Path, exporter: str) -> dict[Path, str | None] | None:
    """``resolved path -> recorded SHA-256`` for ``exporter``'s manifest at
    ``root``, or ``None`` when there is none (or it belongs to another exporter,
    or is unreadable). A version-1 manifest lists bare paths, recorded as
    ``None``."""
    try:
        data = json.loads((root / EXPORT_MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("exporter") != exporter:
        return None
    files = data.get("files")
    if isinstance(files, list):
        return {(root / f).resolve(): None for f in files if isinstance(f, str)}
    if isinstance(files, dict):
        return {
            (root / f).resolve(): digest if isinstance(digest, str) else None
            for f, digest in files.items()
            if isinstance(f, str)
        }
    return None


def _read_export_journal(root: Path) -> list[tuple[Path, str | None]]:
    """``(resolved path, SHA-256)`` for each write an interrupted run began. A
    line from before hashes were journalled records ``None``. A link at the
    journal's name is no journal of ours."""
    if not _is_own_journal(root / EXPORT_JOURNAL_NAME):
        return []
    try:
        lines = (root / EXPORT_JOURNAL_NAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out: list[tuple[Path, str | None]] = []
    for line in lines:
        if not line.strip():
            continue
        rel, _, digest = line.partition("\t")
        out.append(((root / rel).resolve(), digest or None))
    return out


def _is_own_journal(journal: Path) -> bool:
    """Whether ``journal`` is a regular file with one name, as an export makes it.

    A symlink, a hard link to another file or a FIFO is something else's.
    """
    try:
        found = journal.lstat()
    except OSError:
        return False
    return stat.S_ISREG(found.st_mode) and found.st_nlink == 1


def _append_export_journal(root: Path, path: Path, digest: str) -> None:
    """Append one line to the journal, never through a link planted at its name."""
    rel = path.relative_to(root.resolve()).as_posix()
    journal = root / EXPORT_JOURNAL_NAME
    if not _is_own_journal(journal):
        journal.unlink(missing_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(journal, flags, 0o644), "a", encoding="utf-8") as fh:
        fh.write(f"{rel}\t{digest}\n")


_SEVERITY_CALLOUT: dict[str, str] = {
    "ERROR": "danger",
    "WARNING": "warning",
    "INFO": "info",
}

_STATUS_CALLOUT: dict[str, str] = {
    Status.ACTIVE: "success",
    Status.INCONSISTENCY: "danger",
    Status.PROVENANCE_STALE: "warning",
    Status.SUPERSEDED: "note",
    Status.RETRACTED: "failure",
}


def render_particle(particle: Particle, effective_confidence: float | None = None) -> str:
    """Render a single particle as a Markdown callout block."""
    callout_type = _STATUS_CALLOUT.get(particle.status, "note")
    conf_display = (
        f"{effective_confidence:.2f}"
        if effective_confidence is not None
        else f"{particle.confidence.value:.2f}"
    )
    title = f"Particle [{particle.status}] — confidence: {conf_display}"

    lines = [
        f"> [!{callout_type}] {title}",
        f"> **Content:** {md_text(particle.content)}",
        f"> **Uncertainty:** {md_text(str(particle.uncertainty_nature))}",
        f"> **Asserted by:** {md_text(particle.asserted_by)}",
        f"> **Asserted at:** {particle.asserted_at.isoformat()}",
        f"> **ID:** {md_code_span(particle.id)}",
    ]

    # The asserter, the provenance ids and the status reason are stored text,
    # each written as one inert line (security review 2026-10-28-1, O1).
    if particle.provenance:
        pref = particle.provenance[0]
        source = f"{pref.corpus_entry_id} / {pref.snapshot_id or '—'}"
        lines.append(f"> **Source:** {md_text(source)}")

    if particle.status_reason:
        lines.append(f"> **Status reason:** {md_text(str(particle.status_reason))}")

    return "\n".join(lines)


def render_stance_callout(positions: list[StancePosition]) -> str:
    """Render a claim's query-time agreement distribution as a callout.

    Holders are grouped Endorses / Disputes, each attributed and cited by the
    stance particle. Returns ``""`` for an empty distribution. The callout
    carries the M6 unverified-grouping caveat so the holder set is never read as
    a count of verified agents, and is labelled as *not* factual confidence (the
    §4 MUST: agreement is surfaced beside, never folded into, the claim's own
    confidence).
    """
    if not positions:
        return ""

    def _row(p: StancePosition) -> str:
        mag = f", magnitude {p.magnitude:.2f}" if p.magnitude is not None else ""
        short = identifier(p.stance_particle_id.split("-")[0])
        return f"> - {md_text(p.holder)} (conf {p.effective_confidence:.2f}{mag}) `{short}`"

    lines = ["> [!agreement] Positions on this claim (query-time; not factual confidence)"]
    endorses = [p for p in positions if p.kind == RelationType.ENDORSES]
    disputes = [p for p in positions if p.kind == RelationType.DISPUTES]
    if endorses:
        lines.append("> **Endorses:**")
        lines.extend(_row(p) for p in endorses)
    if disputes:
        lines.append("> **Disputes:**")
        lines.extend(_row(p) for p in disputes)
    lines.append("> _Holders are unverified raw keys — a count of keys, not verified agents._")
    return "\n".join(lines)


def render_contested_callout(
    reading: ContestednessReading | None = None,
    *,
    badge: ContestedBadge | None = None,
    positions: list[StancePosition] | None = None,
) -> str:
    """Render one composed ``[!contested]`` callout for a claim.

    ``badge`` is the composed basis-carrying badge; the callout names the fired
    bases and adds one attribution block per basis from whichever drill-down
    payloads the caller supplied — the divergence ``reading`` (per-policy
    renderings, sorted most- to least-confident so the extremes are nameable),
    the stance ``positions`` (the disputing holders, plus the M6 caveat the
    badge carries), and the inconsistency id the badge itself holds. Returns
    ``""`` when no badge fired — absence of a badge is never rendered as an
    explicit "uncontested" (§3).

    Called with only a ``reading`` (the earlier signature), it derives a
    divergence-only badge gated by ``config.contestedness.callout_threshold``
    so existing callers keep today's behavior.

    The callout is **disclosure, not discount**: it
    never moves the claim's own confidence, which the particle block shows.
    """
    if badge is None:
        # Legacy divergence-only path: threshold-gate the reading.
        if reading is None:
            return ""
        from particles.config import get_config

        if reading.spread < get_config().contestedness.callout_threshold:
            return ""
        badge = ContestedBadge(bases=["divergence"])

    lines = [f"> [!contested] Contested ({', '.join(badge.bases)}; not factual confidence)"]
    if "stance" in badge.bases:
        disputes = [p for p in positions or [] if p.kind == RelationType.DISPUTES]
        if disputes:
            lines.append("> **Stance — disputed by:**")
            for p in disputes:
                mag = f", magnitude {p.magnitude:.2f}" if p.magnitude is not None else ""
                short = identifier(p.stance_particle_id.split("-")[0])
                holder = md_text(p.holder)
                lines.append(f"> - {holder} (conf {p.effective_confidence:.2f}{mag}) `{short}`")
        else:
            lines.append("> **Stance:** at least one holder disputes this claim.")
        if badge.caveat:
            lines.append(f"> _{badge.caveat}_")
    if "divergence" in badge.bases:
        if reading is not None:
            ordered = sorted(reading.renderings, key=lambda r: (-r.effective_confidence, r.policy))
            lines.append(f"> **Divergence across trust policies (spread {reading.spread:.2f}):**")
            lines.extend(
                f"> - **{md_text(r.policy)}:** {r.effective_confidence:.2f}" for r in ordered
            )
        else:
            lines.append(
                "> **Divergence:** effective confidence spreads across the viewer's "
                "policy set (local policy + adopted lenses)."
            )
    if "inconsistency" in badge.bases and badge.inconsistency_id:
        lines.append(
            f"> **Inconsistency:** open INCONSISTENCY {md_code_span(badge.inconsistency_id)} "
            "references this claim."
        )
    lines.append("> _The claim's own confidence is unchanged — disclosure, never a discount._")
    return "\n".join(lines)


def render_particles(
    particles: list[Particle],
    effective_confidences: list[float] | None = None,
    agreement_distributions: list[list[StancePosition]] | None = None,
    contestedness: list[ContestednessReading] | None = None,
    contested: list[ContestedBadge | None] | None = None,
) -> str:
    """Render a list of particles as a Markdown document.

    When ``contested`` is supplied (parallel to ``particles``),
    each badged particle gets **one** composed ``[!contested]`` callout naming
    its fired bases, with per-basis attribution drawn from whichever payloads
    are also supplied; the ``[!agreement]`` callout then renders only for the
    endorse-only (uncontested) distributions. Without badges the earlier
    behavior holds: ``agreement_distributions`` appends each
    stance callout, and ``contestedness`` appends a
    divergence-only callout when the spread crosses the configured threshold.
    """
    if not particles:
        return "_No particles to display._\n"
    parts: list[str] = [f"# Particles ({len(particles)})\n"]
    for i, p in enumerate(particles):
        ec = (
            effective_confidences[i]
            if effective_confidences and i < len(effective_confidences)
            else None
        )
        parts.append(render_particle(p, ec))
        badge = contested[i] if contested and i < len(contested) else None
        positions = (
            agreement_distributions[i]
            if agreement_distributions and i < len(agreement_distributions)
            else []
        )
        reading = contestedness[i] if contestedness and i < len(contestedness) else None
        if contested is not None:
            # one composed callout per badged claim; [!agreement]
            # remains for the endorse-only (uncontested) distribution.
            if badge is not None:
                parts.append(render_contested_callout(reading, badge=badge, positions=positions))
            elif positions and not any(sp.kind == RelationType.DISPUTES for sp in positions):
                parts.append(render_stance_callout(positions))
        else:
            if positions:
                parts.append(render_stance_callout(positions))
            callout = render_contested_callout(reading)
            if callout:
                parts.append(callout)
        parts.append("")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Sources trailer + memory bullets (fork #2, §4–§5).
# Shared, store-free formatting: the projection renderer emits these; the
# session-start freshness check parses them back.
# ---------------------------------------------------------------------------

#: Matches one sources trailer, capturing the comma-separated id list.
SOURCES_TRAILER_RE = re.compile(r"<!--\s*sources:\s*(?P<ids>[^>]*?)\s*-->")


def particle_short_id(particle_id: str) -> str:
    """Eight-char particle-id prefix — the ``p-<shortid>`` display body."""
    return particle_id[:8]


def format_sources_trailer(short_ids: Iterable[str]) -> str:
    """The per-section provenance trailer (fork #2).

    A single HTML-comment line listing the cited / selected particle short-ids
    (sorted, de-duplicated) — the machine-diffable selection fingerprint the
    freshness check compares. Returns ``""`` for an empty input.
    """
    unique = sorted(set(short_ids))
    if not unique:
        return ""
    return "<!-- sources: " + ", ".join(f"p-{sid}" for sid in unique) + " -->\n"


def parse_sources_trailers(text: str) -> set[str] | None:
    """Extract the union of all sources-trailer ids in ``text`` (``p-`` stripped).

    Returns ``None`` when no trailer is present — the caller's parse-failure
    signal (fall back to the full digest). An empty trailer
    (``<!-- sources: -->``) parses as the empty set, which is distinct.
    """
    trailers = SOURCES_TRAILER_RE.findall(text)
    if not trailers:
        return None
    ids: set[str] = set()
    for raw in trailers:
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            if token.startswith("p-"):
                token = token[2:]
            ids.add(token)
    return ids


def format_memory_bullet(
    content: str,
    short_id: str,
    contested_by: str | None = None,
    contested_bases: Iterable[str] = (),
) -> str:
    """One ranked memory-index bullet — digest-style, deterministic.

    The line carries the belief content and its short-id drill-down handle
    (resolved via the MCP tools); a contested belief is flagged
    rather than omitted — an agent must *know* a belief is disputed.
    ``contested_bases`` names the composed badge's fired bases
    — "⚠ contested (stance, divergence) — …" — keeping the "(vs. p-xxx)"
    drill-down when the inconsistency basis fired (``contested_by``). With no
    bases supplied, a bare ``contested_by`` renders the pre-badge
    inconsistency-only flag unchanged. No timestamp, no volatile field:
    byte-stable for a given input (the §2 idempotent-render belt). HTML comment
    delimiters in ``content`` are escaped, so a belief cannot write a region
    sentinel (:func:`neutralize_comment_delimiters`), and the content is one
    line whose warning sign is escaped, so stored text cannot forge the
    contested badge, and whose invisible format characters are dropped
    (:func:`_inert_bullet`; security review 2026-10-28-2, AA22).
    """
    flat = neutralize_comment_delimiters(_inert_bullet(content))
    bases = [b for b in contested_bases if b in _BADGE_BASES]
    versus = f" (vs. p-{identifier(contested_by)})" if contested_by else ""
    if bases:
        return f"- ⚠ contested ({', '.join(bases)}) — {flat}{versus} `p-{identifier(short_id)}`"
    if contested_by:
        return f"- ⚠ contested — {flat}{versus} `p-{identifier(short_id)}`"
    return f"- {flat} `p-{identifier(short_id)}`"


#: One memory-index bullet as :func:`format_memory_bullet` writes it: the
#: contested bases when the badge named them, and the closing short-id handle.
_MEMORY_BULLET_RE = re.compile(
    r"^- (?:⚠ contested(?: \((?P<bases>[^)]*)\))? — )?.*`p-(?P<id>[0-9A-Za-z-]+)`\s*$"
)


def parse_memory_bullet(line: str) -> tuple[str, list[str]] | None:
    """Read back a :func:`format_memory_bullet` line: ``(short_id, contested_bases)``.

    Returns ``None`` for a line that is not a memory bullet. A line flagged
    contested without named bases (the pre-badge inconsistency-only form)
    yields an empty basis list, as does an uncontested one.
    """
    match = _MEMORY_BULLET_RE.match(line)
    if match is None:
        return None
    raw = match.group("bases")
    # Only the badge's own labels are bases: a hand-edited or older bullet
    # cannot put another word into the exposure record (AA22).
    bases = [b.strip() for b in raw.split(",") if b.strip() in _BADGE_BASES] if raw else []
    return match.group("id"), bases


#: The contested badge's basis labels, the only words a bullet's
#: bases may hold.
_BADGE_BASES = frozenset({"stance", "divergence", "inconsistency"})


@dataclass(frozen=True)
class DigestEntry:
    """One belief's pre-gathered data for the session-start digest.

    The assembly side (``particles/mcp/resources``) fills these — content,
    query-time effective confidence, subject canonical names, ``asserted_at``,
    and the referencing INCONSISTENCY id when the belief is contested—
    and hands a pre-ordered list to :func:`render_digest`. This keeps the
    formatter pure (no session, no trust math, no clock).
    """

    content: str
    effective_confidence: float
    subjects: tuple[str, ...]
    asserted_at: datetime
    contested: str | None = None
    #: the composed badge's fired basis labels (empty when no badge
    #: fired or the badge is disabled). ``contested`` above keeps its §7
    #: meaning — the open INCONSISTENCY id, now exactly the ``inconsistency``
    #: basis's drill-down.
    contested_bases: tuple[str, ...] = ()


def reference_withheld_clause(count: int) -> str:
    """The words for beliefs an unqueried surface left out as reference."""
    return f"{count} reference belief(s) answer questions but are not listed"


def observer_scope_line(note: ObserverScopeNote, reference_withheld: int = 0) -> str:
    """The one-line disclosure a project-observer read carries. Never silent.

    ``reference_withheld`` is the digest's count of beliefs left out because
    only reference entries put them in view; zero adds nothing.
    """
    if not note.engaged:
        line = (
            f"_Project observer `{note.project}` not applied: this store has not been "
            "rescoped yet (`particles memory rescope`), so this is the whole store"
        )
        if reference_withheld:
            line += f"; {reference_withheld_clause(reference_withheld)}"
        return line + "._"
    line = (
        f"_Observer: project `{note.project}` — {note.in_scope} of {note.total} ACTIVE "
        "belief(s) in scope (global, or observed in this project)"
    )
    if reference_withheld:
        line += f"; {reference_withheld_clause(reference_withheld)}"
    if note.unattributed:
        line += f"; {note.unattributed} unattributed"
    if note.lapsed:
        line += f"; {note.lapsed} lapsed (no source states them any more)"
    if note.attribution:
        line += f". {note.attribution.rstrip('.')}"
    return line + "._"


def render_digest(
    store: str,
    entries: list[DigestEntry],
    total_active: int,
    observer: ObserverScopeNote | None = None,
    spend_line: str | None = None,
) -> str:
    """Render a store's ACTIVE beliefs as a terse session-start digest.

    The text of :func:`render_digest_located`, which documents the format.
    """
    return render_digest_located(store, entries, total_active, observer, spend_line)[0]


@dataclass(frozen=True)
class RetirementSource:
    """One source's automatic retirements, as the digest discloses them.

    The gather (``operations.retirement_notice``) groups the retirements by the
    corpus entry their replacing claims came from and fills one of these per
    entry, newest first; the renderer stays pure.
    """

    #: How the source is named: ``session 4f2a…``, ``memory file notes.md``.
    label: str
    #: The newest retirement's date, ``YYYY-MM-DD``.
    date: str
    #: Claims this source retired in the window.
    count: int
    #: One retired claim and the claim that replaced it.
    example_retired: str
    example_replacement: str
    #: The command that restores them: ``--from-entry`` for a source, the
    #: claim's id when it is the only one.
    restore: str


def quoted_claim(text: str, limit: int = 140) -> str:
    """A stored claim in quotation marks, on one line it cannot leave.

    A quotation mark inside the claim is escaped, so a claim cannot close its
    own quotes and pass text off as the line's. Every section delivered at
    session start quotes a claim through here.
    """
    flat = _inert_line(text).replace('"', '\\"')
    return f'"{flat if len(flat) <= limit else flat[: limit - 1] + "…"}"'


def render_retirement_notice(
    sources: list[RetirementSource], *, window: str, max_sources: int, more_command: str
) -> list[str]:
    """The digest's automatic-retirement section, one line per source.

    ``window`` completes the header ("since your last session", "in the last
    7 days"). At most ``max_sources`` source lines are listed, newest first,
    then one line counts the rest and names ``more_command``. The header counts
    every retirement whatever the cut, so a bulk retirement from one source
    takes one line and cannot push the others out of view. No sources, no
    lines: the digest is byte-identical to one rendered without the section.
    Each claim is flattened and quoted, so a claim cannot add a line of its own.
    """
    if not sources:
        return []
    total = sum(s.count for s in sources)
    noun = "source" if len(sources) == 1 else "sources"
    lines = [f"_Retired automatically {window}: {total}, from {len(sources)} {noun}._"]
    for src in sources[:max_sources]:
        # The label holds a source's URI tail, which its author controls, so it
        # is escaped like the claims beside it: no line, markup or format
        # character of its own, and no forged `` · restore:`` tail.
        label = _inert_line(src.label)
        example = f"{quoted_claim(src.example_retired)} → {quoted_claim(src.example_replacement)}"
        if src.count == 1:
            lines.append(f"- {label} ({src.date}) retired 1: {example} · restore: {src.restore}")
        else:
            lines.append(
                f"- {label} ({src.date}) retired {src.count}, e.g. {example}"
                f" · restore all: {src.restore}"
            )
    rest = sources[max_sources:]
    if rest:
        claims = sum(s.count for s in rest)
        lines.append(f"- {len(rest)} more source(s) retired {claims} claim(s): `{more_command}`")
    return lines


def render_digest_located(
    store: str,
    entries: list[DigestEntry],
    total_active: int,
    observer: ObserverScopeNote | None = None,
    spend_line: str | None = None,
    refused_line: str | None = None,
    retirement_lines: list[str] | None = None,
    *,
    reference_withheld: int = 0,
) -> tuple[str, list[int]]:
    """Render the digest, and where each entry's line starts in it.

    Returns ``(markdown, offsets)``: ``offsets[i]`` is the character offset in
    ``markdown`` at which ``entries[i]``'s line begins. A caller that cuts the
    text to a prefix can tell which entries survived the cut from these alone,
    whatever the entries' content holds.

    The ``MEMORY.md`` analog: one line per belief, **already ordered by the
    caller** (effective confidence, descending). An index, not a dump —
    provenance and ids are a ``particle_show`` away, so the artifact stays within
    a client's context budget. A contested belief is flagged with the composed
    badge's fired bases and, when the inconsistency basis fired, the
    open INCONSISTENCY id (the MUST this digest inherits). When
    fewer entries are shown than ``total_active`` the footer discloses the
    truncation (no silent cap).

    ``observer`` is set when the digest was read through a project
    observer: ``total_active`` is then the in-scope population the entries were
    ranked from, and one line says which observer, how many beliefs are in
    scope, and how many the store holds. With no observer the output is
    byte-identical to before.

    ``spend_line`` is the store's recorded LLM spend, rendered by
    the caller; it closes the digest as one italic line. ``None`` (no run has
    recorded usage yet) leaves the output byte-identical to before.

    ``refused_line`` says how many sources are not in memory
    because the extraction model declined them, as one italic line before the
    spend line. ``None`` leaves the output byte-identical to before.

    ``retirement_lines`` (:func:`render_retirement_notice`) go
    directly under the header, before the ranked list, so a byte budget that
    cuts the digest cuts the list and never the disclosure. Empty or ``None``
    leaves the output byte-identical to before.

    ``reference_withheld`` is how many beliefs the caller left
    out because only reference entries put them in view. Under an observer it
    joins the observer line; store-wide it is one italic line of its own under
    the header. Zero leaves the output byte-identical to before.

    Pure: no session and no clock — ``asserted_at`` renders as its date, and
    recency is already folded into the effective-confidence ordering, so the
    output is deterministic for a given input.
    """
    header = f"# Memory digest — {store}"
    if observer is not None:
        scope_lines = [observer_scope_line(observer, reference_withheld), ""]
    elif reference_withheld:
        scope_lines = [
            f"_{reference_withheld_clause(reference_withheld)} (`particles query` finds them)._",
            "",
        ]
    else:
        scope_lines = []
    if retirement_lines:
        scope_lines = [*retirement_lines, "", *scope_lines]
    if not entries:
        where = (
            f"in view for project `{observer.project}` in `{store}`"
            if observer is not None and observer.engaged
            else f"in `{store}`"
        )
        empty = [header, "", *scope_lines, f"_No ACTIVE beliefs {where}._"]
        if refused_line is not None:
            empty += ["", f"_{refused_line}_"]
        if spend_line is not None:
            empty += ["", f"_{spend_line}_"]
        return "\n".join(empty) + "\n", []

    shown = len(entries)
    entry_rows: list[int] = []
    lines = [
        header,
        "",
        *scope_lines,
        f"_{shown} of {total_active} ACTIVE belief(s), ranked by effective confidence._",
        "",
    ]
    for e in entries:
        # A belief is one line: its stored text and subject names are
        # flattened, so they cannot add lines that read as the digest's own
        # bullets or headings (security review 2026-10-26-1, W33, W43).
        names = ", ".join(_inert_subject_name(name) for name in e.subjects)
        subjects = f" _({names})_" if e.subjects else ""
        # the composed badge names its fired bases; the INCONSISTENCY
        # id stays as the inconsistency basis's drill-down. A bases-less entry
        # renders the pre-badge inconsistency-only flag unchanged. The badge
        # leads the claim, as on a memory bullet, so a cut never separates it
        # from the claim it flags.
        if e.contested_bases:
            contested = f"⚠ contested ({', '.join(e.contested_bases)})"
            if e.contested:
                contested += f" by `{e.contested}`"
            contested += " — "
        elif e.contested:
            contested = f"⚠ contested by `{e.contested}` — "
        else:
            contested = ""
        entry_rows.append(len(lines))
        lines.append(
            f"- **{e.effective_confidence:.2f}** {contested}{_inert_line(e.content)}{subjects} · "
            f"{e.asserted_at.date().isoformat()}"
        )
    if shown < total_active:
        lines += [
            "",
            f"_Showing the top {shown} of {total_active} by effective confidence; "
            f"{total_active - shown} not shown._",
        ]
    if refused_line is not None:
        lines += ["", f"_{refused_line}_"]
    if spend_line is not None:
        lines += ["", f"_{spend_line}_"]
    # Each line is joined by one "\n", so a line starts after the lengths of
    # every line before it plus their separators.
    starts: list[int] = []
    pos = 0
    for line in lines:
        starts.append(pos)
        pos += len(line) + 1
    return "\n".join(lines) + "\n", [starts[row] for row in entry_rows]


def _one_line(text: str) -> str:
    """``text`` with every run of whitespace, line breaks included, made one
    space, and no invisible format character."""
    return " ".join(without_format_chars(text).split())


#: The characters a digest line's own markup is made of: emphasis, code spans,
#: the escape itself, the contested badge's warning sign and the middle dot
#: that opens the line's date tail.
_DIGEST_MARKUP = re.compile(r"([\\*_`⚠·])")


def _inert_line(text: str) -> str:
    """``text`` on one line, with the markup a digest line is built from escaped.

    A belief's stored text follows the line's real confidence figure and
    badge, so unescaped it could carry a second bold figure or a badge of its
    own that reads as the digest's (security review 2026-10-27-1, W33, W43),
    or a `` · <date>`` tail that reads as the line's own date. Bidirectional
    and invisible format characters are dropped, so the line displays in the
    order it is stored (2026-10-28-2, O28).
    """
    return _DIGEST_MARKUP.sub(r"\\\1", _one_line(text))


def _inert_subject_name(name: str) -> str:
    """A subject name as one entry of a digest line's subject list.

    The list is joined with ``, ``, so a comma inside one name is escaped and
    one subject never reads as two (security review 2026-10-30-1, AB64).
    """
    return _inert_line(name).replace(",", "\\,")


def inert_listing_text(text: str) -> str:
    """A belief's stored text as the content of one projected listing bullet.

    The listing a ``particles project`` section writes without synthesis
    follows each belief with the engine's own short-id handle and confidence
    figure. The text is one line in the article entity form
    (:func:`~particles.render.escape.prose_text`), so it carries no HTML,
    image, embed or invisible character, with the digest line's markup
    characters escaped, so it cannot imitate a second handle or figure, and
    with its comment delimiters escaped, so it cannot write a region sentinel
    (security review N26; 2026-10-30-1, AB22, AB36).
    """
    return neutralize_comment_delimiters(_DIGEST_MARKUP.sub(r"\\\1", prose_text(text)))


def _inert_bullet(text: str) -> str:
    """``text`` on one line, with no format character and its warning sign escaped.

    A memory bullet's content follows the badge position, so a leading
    warning sign would read as the contested badge, to an agent and to
    :func:`parse_memory_bullet`. Emphasis and code spans are kept: the region
    is read as an agent's standing memory, its rules quote commands, and the
    bullet's own short-id handle is always the last one on the line (AA22).
    """
    return _one_line(text).replace("⚠", "\\⚠")


def render_lint_finding(finding: LintFinding) -> str:
    """Render a single lint finding as a Markdown callout block."""
    callout_type = _SEVERITY_CALLOUT.get(finding.severity, "note")
    ref = finding.particle_id or finding.corpus_entry_id or "—"
    title = f"Lint [{finding.finding_type}] — {finding.severity}"

    # A finding's detail and action carry stored text (a subject's name and
    # description, a model's explanation), so each is one inert line inside the
    # callout (security review 2026-10-28-1, O37).
    lines = [
        f"> [!{callout_type}] {title}",
        f"> **Detail:** {md_text(finding.detail)}",
        f"> **Reference:** {md_code_span(ref)}",
    ]
    if finding.recommended_action:
        lines.append(f"> **Action:** {md_text(finding.recommended_action)}")

    return "\n".join(lines)


def render_lint_report(report: LintReport) -> str:
    """Render a full LintReport as a Markdown document."""
    lines = [
        f"# Lint Report — {report.run_at.isoformat()}",
        "",
        "## Summary",
        "",
    ]
    if report.summary:
        for finding_type, count in sorted(report.summary.items()):
            lines.append(f"- **{finding_type}**: {count}")
    else:
        lines.append("_No findings._")

    lines += ["", "## Findings", ""]

    if not report.findings:
        lines.append("_No findings._")
    else:
        for finding in report.findings:
            lines.append(render_lint_finding(finding))
            lines.append("")

    return "\n".join(lines)
