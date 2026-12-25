# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The one escaping layer for exporter output.

Every stored string an exporter writes (a subject's name, a property value, a
taxonomy tag, an external id, a provenance field, an alias, claim text, a lint
finding's detail) is untrusted: an agent key, an imported bundle, an authority
label or an extraction of a hostile source chooses it. Written raw, it can
become structure the engine did not write: a frontmatter key, an HTML element,
a Logseq macro or property, a fenced code block, a table column or a second
link (security review 2026-10-28-1, O1, O2, O37, O38).

Each function here makes a string inert in exactly one output context, and is
named for it. An exporter never writes a stored string except through one of
them; ``tests/test_export_escaping_guard.py`` fails on an exporter module that
interpolates a value into its output without one.

Markdown text has two forms. :func:`md_text` backslash-escapes, for one line
the exporter composes (a heading, a list item, a callout line, link text).
:func:`prose_text` and :func:`synthesized_prose` write HTML entities instead,
which is idempotent, for prose that may pass through the article backstop a
second time (a cached article, the structured listing).

Store-free and pure: a Client-layer module both the exporters and
the article renderer depend on downward.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Iterable

from particles.core.observer_scope import _BLANK_GLYPHS, _default_ignorable

__all__ = [
    "anki_deck",
    "anki_field",
    "csv_cell",
    "csv_cell_text",
    "csv_row",
    "identifier",
    "logseq_alias",
    "logseq_page_ref",
    "logseq_prose",
    "logseq_property_key",
    "logseq_property_value",
    "logseq_tag",
    "logseq_text",
    "md_code_span",
    "md_link",
    "md_link_label",
    "md_table_cell",
    "md_text",
    "prose_code_span",
    "prose_text",
    "synthesized_prose",
    "without_format_chars",
    "wikilink",
    "wikilink_target",
    "with_line_feeds",
    "yaml_scalar",
]

# Every character CommonMark, YAML 1.1 or a terminal reads as a line break.
_LINE_BREAKS = re.compile(r"\s*[\r\n\v\f\x85  ]+\s*")
_PERCENT_RUN = re.compile(r"%{2,}")
_FENCE_RUN = re.compile(r"`{3,}|~{3,}")
# The query reader trims a span with JavaScript's ``trim``, which takes every
# Unicode space and line break, so any of them may stand before the ``=``.
_DATAVIEW_INLINE = re.compile(r"(`+\s*)=")
# What Dataview's two inline forms open on, at the start of a trimmed span.
_QUERY_OPENING = re.compile(r"^\$?=")
# A hiccup vector (``[:img {...}]``), which Logseq renders as an HTML element.
_HICCUP = re.compile(r"\[:")
# Every line ending a reader takes that is not a line feed.
_OTHER_LINE_ENDS = re.compile(r"\r\n?|[\v\f\x85\u2028\u2029]")
_LOGSEQ_BLOCK = re.compile(r"#\+(?=begin_)", re.I)
_FENCE_ENTITY = {"`": "&#96;", "~": "&#126;"}

# A character that opens a block when it starts a line: an ATX heading, a
# quote (and so a callout header), a list item or thematic break, a setext
# underline, a table row or delimiter row, a fence, or a link reference
# definition. ``[[`` stays a wikilink, so only a single ``[`` is escaped.
_BLOCK_START = re.compile(r"^(?:[#>+*=_|:~-]|\[(?!\[))")
_ORDERED_LIST_START = re.compile(r"^(\d{1,9})([.)])")
# A trailing `` ^id`` names an Obsidian block, which a link can then target.
_BLOCK_ID_TAIL = re.compile(r"(\s)\^([A-Za-z0-9-]+)$")


#: C0 and C1 controls other than tab and the line breaks every context reads
#: as one (line feed, vertical tab, form feed, carriage return, next line).
_CONTROLS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x84\x86-\x9f]")


def _invisible(ch: str) -> bool:
    """A format character, or a character a renderer draws as nothing.

    The invisible set is the project-key rule's: Unicode's default-ignorable
    code points (the variation selectors and the combining grapheme joiner
    among them) and the letters and symbols that render blank (the Hangul
    fillers, the braille blank), so one rule decides what reads as nothing
    (security review 2026-10-30-1, AB23).
    """
    return unicodedata.category(ch) == "Cf" or _default_ignorable(ch) or ch in _BLANK_GLYPHS


def without_format_chars(text: str) -> str:
    """``text`` without its invisible characters and its control characters.

    A bidirectional override or isolate makes text display in an order other
    than the one it is stored in, so a name can read as another word or with
    another file extension, and a zero-width character hides a difference
    between two names that look the same. None of them is visible, so none
    carries anything a reader of the export can see (security review
    2026-10-28-2, AA34, O28). The same holds for a variation selector, a
    grapheme joiner or a blank glyph, and a control character other than a
    tab or a line break drives a terminal that prints the file rather than
    showing anything (2026-10-30-1, AB23, AB72). Tabs and line breaks are kept
    for the caller to lay out.
    """
    text = _CONTROLS.sub("", text)
    if text.isascii():
        return text
    return "".join(ch for ch in text if not _invisible(ch))


def with_line_feeds(text: str) -> str:
    """``text`` with every line ending written as a line feed.

    CommonMark ends a line at a carriage return too, so a rule that finds line
    starts by line feeds alone would miss a heading or keep a code span the
    reader ends (security review 2026-12-24-1, RE13).
    """
    return _OTHER_LINE_ENDS.sub("\n", text)


def _one_line(text: str) -> str:
    """``text`` with every line break, and the space around it, made one space."""
    return _LINE_BREAKS.sub(" ", without_format_chars(text)).strip()


def _words(text: str) -> str:
    """``text`` with every run of whitespace made one space and no format character."""
    return " ".join(without_format_chars(text).split())


# ---------------------------------------------------------------------------
# Markdown (CommonMark, Obsidian, the wiki)
# ---------------------------------------------------------------------------


#: A backslash escape, or a run of backticks: what CommonMark reads a line's
#: code spans from.
_SPAN_TOKEN = re.compile(r"\\[!-/:-@\[-`{-~]|`+")
_BACKTICKS = re.compile(r"`+")
#: A colon after another, the end of a ``key::`` field or property marker.
_FIELD_COLON = re.compile(r"(?<=:):")
#: Where a hash opens no tag: inside a URL, an entity or a ``[[#heading]]``
#: link, or straight after a letter or digit (``C#``).
_NO_TAG = (
    r"[A-Za-z][A-Za-z0-9+.-]{0,20}://[^\s()\[\]\"'<>]*|&#(?:\d+|[xX][0-9a-fA-F]+);"
    r"|\[\[#[^\[\]]*\]\]|[^\W_]#"
)
#: Any other run of hashes before a name, and whether that name is only digits, which
#: Logseq reads as a tag and Obsidian does not.
_TAG = r"(?P<tag>#+)(?=[^\s#])(?P<number>(?=\d+(?![\w/-])))?|#+"
_TAG_TOKEN = re.compile(rf"{_NO_TAG}|{_TAG}")
#: The same, reading backslash escapes first, a pair at a time, so whether a hash
#: is escaped rests on the whole run of backslashes before it.
_TAG_TOKEN_ESCAPES = re.compile(rf"\\[!-/:-@\[-`{{-~]|{_NO_TAG}|{_TAG}")


def _no_tag(
    text: str, hash_: str, *, numbers: bool = False, tokens: re.Pattern[str] = _TAG_TOKEN_ESCAPES
) -> str:
    """``text`` with ``hash_`` in place of every hash that would open a tag."""

    def write(m: re.Match[str]) -> str:
        if m["tag"] is None or (m["number"] is not None and not numbers):
            return m.group()
        return hash_ * len(m["tag"])

    return tokens.sub(write, text)


#: How :func:`_inert_inline` writes a colon, a hash and a backtick: escaped, or
#: as entities, which a second pass leaves alone.
_ESCAPED = ("\\:", "\\#", "\\`")
_AS_ENTITIES = ("&#58;", "&#35;", "&#96;")


def _inert_lines(text: str, *, numbers: bool = False) -> str:
    """:func:`_inert_inline` in entity form over each line, so a span ends with its line."""
    lines = text.split("\n")
    return "\n".join(_inert_inline(line, _AS_ENTITIES, numbers=numbers) for line in lines)


def _inert_inline(
    text: str, form: tuple[str, str, str] = _ESCAPED, *, numbers: bool = False
) -> str:
    """``text`` with no field, tag or unpaired backtick live, its code spans kept.

    CommonMark pairs a backtick run with the next run of the same length, so an
    unpaired one would pair with the engine's own code span later on the line
    and take the text between. Each run with no partner in ``text`` is escaped.
    Outside a code span every ``::`` is broken, so no Dataview or Logseq field
    is read, and a hash that would open a tag is escaped. Neither can be escaped
    inside a code span, where a backslash is literal and a tag is not read, so a
    span that holds ``::`` is written as text (security review RC17).
    """

    colon, hash_, tick = form

    def plain(part: str) -> str:
        return _no_tag(_FIELD_COLON.sub(lambda _: colon, part), hash_, numbers=numbers)

    out: list[str] = []
    # Text since the last kept span, joined before it is escaped, so a hash is
    # judged by the character that will follow it.
    pending = ""
    done = position = 0
    while (token := _SPAN_TOKEN.search(text, position)) is not None:
        position = token.end()
        run = token.group()
        if run.startswith("\\"):
            continue
        close = next(
            (m for m in _BACKTICKS.finditer(text, position) if len(m.group()) == len(run)), None
        )
        pending += text[done : token.start()]
        if close is not None and "::" not in text[position : close.start()]:
            # Read with the backtick that follows, so a hash right before the
            # span is seen to have a name after it.
            out += [plain(pending + "`")[:-1], text[token.start() : close.end()]]
            pending = ""
            position = close.end()
        else:
            pending += tick * len(run)
        done = position
    out.append(plain(pending + text[done:]))
    return "".join(out)


def md_text(text: str) -> str:
    """Stored text made inert as one line of exported Markdown.

    For a heading, a list item, a callout title or body line, or link text.
    Placed raw, stored text could carry HTML (a remote ``<img>``, a comment
    that hides the rest of the line), an embed or remote image (``![[…]]``,
    ``![](https://…)``), a link whose text names one place and whose target is
    another, a Logseq macro (``{{…}}``), an Obsidian comment (``%%``), math
    (``$``), a Dataview inline query, a Logseq query block, a code-fence run,
    a footnote reference (``[^…]``) that cites another claim's source, a
    Dataview field (``key:: value``), a tag, an unpaired backtick that would
    take the engine's text after it into a code span (RC17), a line
    break that leaves the block it sits in, or a line-leading marker that
    opens a heading, a quote, a callout, a list or a table (security review
    D36; 2026-10-24-2, P32; 2026-10-25-2, R27; 2026-10-27-1, G4; 2026-10-28-1,
    O1, O37; 2026-10-28-2, AA27). Invisible format characters are dropped
    (:func:`without_format_chars`).

    Every one is backslash-escaped, which CommonMark, Obsidian and Logseq
    render as the literal character, so the text reads as written. Backslashes
    are escaped first so the text cannot cancel an escape. A ``[[wikilink]]``
    stays a link, since a link to a subject's note is how the exported graph
    is navigated.
    """
    text = _one_line(text)
    text = text.replace("\\", "\\\\")
    text = text.replace("<", "\\<")
    text = re.sub(r"!(?=\[)", r"\\!", text)
    text = text.replace("](", "]\\(")
    text = text.replace("[^", "\\[^")
    text = _PERCENT_RUN.sub(lambda m: "\\%" * len(m.group()), text)
    text = text.replace("$", "\\$")
    text = _DATAVIEW_INLINE.sub(r"\1\\=", text)
    text = _LOGSEQ_BLOCK.sub("\\#+", text)
    text = _FENCE_RUN.sub(lambda m: "".join("\\" + c for c in m.group()), text)
    text = text.replace("{{", "\\{\\{")
    text = _BLOCK_ID_TAIL.sub(r"\1\\^\2", text)
    text = _inert_inline(text)
    if _ORDERED_LIST_START.match(text):
        return _ORDERED_LIST_START.sub(r"\1\\\2", text, count=1)
    return _BLOCK_START.sub(lambda m: "\\" + m.group(), text, count=1)


def _span_text(text: str) -> str:
    """Stored text as the one line inside a code span, opening no Dataview query (RE11).

    Nothing can be escaped inside a span, so the backslash shows.
    """
    return _QUERY_OPENING.sub(lambda m: "\\" + m.group(), _words(text))


def md_code_span(text: str) -> str:
    """Stored text as one inline code span it cannot leave, and no inline query."""
    return "`" + _span_text(text).replace("`", "'") + "`"


def md_link_label(text: str) -> str:
    """Stored text made safe as the visible label of a link the exporter writes.

    A label sits inside ``[[target|label]]`` or ``[label](target)``, where a
    backslash escape is not reliably honoured, so brackets become parentheses
    (the label cannot close the link and open another) and ``<`` becomes an
    entity (security review D36). A backtick becomes an apostrophe, and a space
    splits a ``::`` and a tag's hash from its name (RC17).
    """
    text = _FIELD_COLON.sub(" :", _words(text)).replace("`", "'")
    text = _no_tag(text, "# ", tokens=_TAG_TOKEN)
    return text.replace("[", "(").replace("]", ")").replace("<", "&lt;")


# Characters that end or break a Markdown link target, written percent-encoded.
_LINK_TARGET_ESCAPES = {c: f"%{ord(c):02X}" for c in " ()<>[]{}\\`\"'\t\r\n|"}


def md_link(label: str, uri: str) -> str:
    """A stored URI as a link with an inert label, or as inert text.

    Only an ``http(s)`` URI becomes a link target, with every character that
    could close the target or open another construct percent-encoded; any
    other scheme is written as text (security review 2026-10-27-1, G5). A
    format character in the target is dropped, as in every other context.
    """
    text = md_text(md_link_label(label))
    if not re.match(r"https?://", uri, re.I):
        return f"{text} ({md_text(uri)})" if label != uri else text
    target = "".join(_LINK_TARGET_ESCAPES.get(c, c) for c in without_format_chars(uri))
    return f"[{text}]({target})"


def md_table_cell(text: str) -> str:
    """Stored text as one cell of a Markdown table row.

    The cell is one inert line whose pipes are escaped, so the text stays in
    its own column and no later cell is spoofed (security review 2026-10-28-1,
    O2).
    """
    return md_text(text).replace("|", "\\|")


def wikilink_target(text: str) -> str:
    """Stored text as the target of an Obsidian or wiki ``[[…]]`` link.

    The target is one line. A bracket would close the link and open another
    construct after it, a pipe would start a label, and ``#`` and ``^`` would
    point it at a heading or block of another note, so brackets become
    parentheses and the other three a dash, as the filename sanitiser writes
    a character a path cannot hold. A backtick is an apostrophe, as it is in a
    file's name, and ``::`` one colon (RC17).
    """
    text = re.sub(r":{2,}", ":", _words(text)).replace("`", "'")
    text = text.replace("[", "(").replace("]", ")")
    return re.sub(r"[|#^]", "-", text)


def wikilink(target: str, label: str | None = None) -> str:
    """An Obsidian ``[[target]]`` or ``[[target|label]]`` link from stored text."""
    if label is None:
        return f"[[{wikilink_target(target)}]]"
    return f"[[{wikilink_target(target)}|{md_link_label(label)}]]"


# ---------------------------------------------------------------------------
# Entity form: prose that may pass through the article backstop again
# ---------------------------------------------------------------------------


def synthesized_prose(text: str) -> str:
    """Model-written article prose made inert, keeping its paragraphs and citations.

    Article synthesis writes prose from stored claims, so a claim that steers
    the model can steer what the prose carries: a remote image whose URL holds
    other claims, raw HTML, an embed, a Logseq macro, an Obsidian comment that
    hides the rest of the note (security review 2026-10-24-2, P31). Layer A
    checks only which particles the prose cites, so this is the backstop.

    Unlike :func:`md_text` the text keeps its line breaks, headings, emphasis,
    ``[^p-…]`` citations and ``[[wikilinks]]``, which the exporters'
    converters need, and inline code (a fence of three or more backticks or
    tildes is not kept). Each live construct is written as an HTML entity
    instead of a backslash escape, so the function is idempotent: a body
    neutralized before it was cached is unchanged when a cache hit passes
    through it again. Invisible characters are dropped, as in every other
    context (security review 2026-10-30-1, AB40). A ``::``, a tag's hash and a
    backtick with no partner on its line are entities too (RC17), and so is the
    colon of a link reference definition (RD11). The engine appends its own
    footnote definitions after this ran.
    """
    text = with_line_feeds(without_format_chars(text)).replace("<", "&lt;")
    text = re.sub(r"!(?=\[)", "&#33;", text)
    text = text.replace("](", "]&#40;")
    # A bracket and a colon end the label of a link reference definition, which
    # makes every ``[text][label]`` and ``[label]`` of the page a live link
    # (security review 2026-12-23-1, RD11). A label may span lines and sit in
    # any quote or list, so the pair is broken wherever it stands.
    text = text.replace("]:", "]&#58;")
    text = text.replace("{{", "&#123;&#123;")
    text = _PERCENT_RUN.sub(lambda m: "&#37;" * len(m.group()), text)
    # A fence opener can start a code block a vault plugin runs (a
    # ``dataviewjs`` block), at a line start or inside a list item or quote, so
    # every run that could open one is written as entities (security review
    # 2026-10-25-1, Q37).
    text = _FENCE_RUN.sub(lambda m: _FENCE_ENTITY[m.group()[0]] * len(m.group()), text)
    # A code span opening on ``=`` is a Dataview inline query (the ``$=`` form
    # is broken by the dollar escape), so that ``=`` becomes an entity, which
    # still reads as ``=`` outside a code span. ``#+BEGIN_`` opens a Logseq
    # advanced query or directive block (security review 2026-10-25-2, R27).
    text = _DATAVIEW_INLINE.sub(r"\1&#61;", text)
    text = _LOGSEQ_BLOCK.sub("&#35;+", text)
    return _inert_lines(text.replace("$", "&#36;"))


# Entities for a line-leading block marker, so the entity form stays idempotent.
_BLOCK_START_ENTITY = {
    "#": "&#35;",
    ">": "&gt;",
    "+": "&#43;",
    "*": "&#42;",
    "=": "&#61;",
    "_": "&#95;",
    "|": "&#124;",
    ":": "&#58;",
    "~": "&#126;",
    "-": "&#45;",
    "[": "&#91;",
}


def prose_text(text: str) -> str:
    """Stored text as one line of an article, with every live construct an entity.

    The entity form :func:`synthesized_prose` writes, so a listing that later
    passes through the prose backstop is unchanged by it, and the line breaks
    go, so a claim cannot leave its list item, heading or footnote (security
    review 2026-10-25-2, R3). A line-leading block marker is an entity too,
    and so is the bracket of a footnote reference, so a claim cites only the
    source the engine names after it, never another claim's (2026-10-28-2,
    AA27). Model prose keeps its citations, since it does not pass through
    here.
    """
    text = synthesized_prose(_words(text)).replace("[^", "&#91;^")
    if _ORDERED_LIST_START.match(text):
        return _ORDERED_LIST_START.sub(
            lambda m: m.group(1) + ("&#46;" if m.group(2) == "." else "&#41;"), text, count=1
        )
    return _BLOCK_START.sub(lambda m: _BLOCK_START_ENTITY[m.group()], text, count=1)


def prose_code_span(text: str) -> str:
    """Stored text as one code span of an article, its backticks entities."""
    return "`" + _span_text(text).replace("`", "&#96;") + "`"


# ---------------------------------------------------------------------------
# YAML frontmatter
# ---------------------------------------------------------------------------

# Characters a YAML double-quoted scalar must not hold raw: YAML 1.1 reads the
# first five as line breaks, and the rest are outside its printable set.
_YAML_UNSAFE = re.compile(r"[\x7f-\x9f  ﻿￾￿\ud800-\udfff]")


def yaml_scalar(value: object) -> str:
    """A stored value as one YAML frontmatter scalar.

    A string is always written double-quoted on one line, its line breaks and
    other control characters escaped, so it cannot add a key, end the
    frontmatter or start a list (security review 2026-10-28-1, O2), and its
    invisible format characters are written as escapes (2026-10-28-2, AA34). A finite
    number or a boolean stays a YAML number or boolean, which cannot carry
    structure either.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return json.dumps(value)
    out = json.dumps(value if isinstance(value, str) else str(value), ensure_ascii=False)
    out = _YAML_UNSAFE.sub(lambda m: f"\\u{ord(m.group()):04x}", out)
    # A format character is written as its escape, so the file shows no
    # reordered text and the value still round-trips (AA34).
    if out.isascii():
        return out
    return "".join(_yaml_escape(c) if unicodedata.category(c) == "Cf" else c for c in out)


def _yaml_escape(ch: str) -> str:
    """``ch`` as a YAML double-quoted escape: ``\\uXXXX``, or ``\\UXXXXXXXX`` above the BMP."""
    code = ord(ch)
    return f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"


# ---------------------------------------------------------------------------
# Logseq
# ---------------------------------------------------------------------------


def _no_property_marker(text: str) -> str:
    """``text`` with a backslash between every two colons, so it holds no ``::``."""
    return _FIELD_COLON.sub(lambda _: "\\:", text)


def logseq_text(text: str) -> str:
    """Stored text as the content of one Logseq block.

    One inert Markdown line (:func:`md_text`, which also escapes ``{{``
    macros), whose ``::`` cannot read as a block property (security review
    2026-10-24-2, P32), and whose ``((`` cannot open a block reference that
    shows another claim's text in its place (2026-10-28-2, AA32). A bracket and
    a colon are parted wherever they stand, code spans included, so no hiccup
    vector becomes an HTML element (2026-12-24-1, RE12).
    """
    text = _no_property_marker(_inert_inline(md_text(text), numbers=True))
    return _HICCUP.sub(lambda _: "[\\:", text).replace("((", "(\\(")


def logseq_prose(text: str) -> str:
    """Neutralized article prose as the lines of one Logseq block.

    The prose keeps its line breaks, and every line after the first is a
    continuation of the block, so a ``key:: value`` line would set a block
    property (a template, a query option). Every ``::`` is broken (security
    review 2026-10-28-2, AA33), with a tag's hash and an unpaired backtick, in
    the entity form :func:`synthesized_prose` writes (RC17). The
    second parenthesis of every ``((`` is an entity, so no line (a References
    line built from a stored URI, an attribution, model prose) holds a block
    reference that shows another claim's text in its place, and invisible
    characters are dropped (2026-10-30-1, AB39, AB40). The colon of every
    ``[:`` is an entity, so no hiccup vector becomes an HTML element
    (2026-12-24-1, RE12). The rule is idempotent, so a cached body passes
    through it unchanged.
    """
    text = _inert_lines(with_line_feeds(without_format_chars(text)), numbers=True)
    return _HICCUP.sub("[&#58;", text).replace("((", "(&#40;")


def logseq_property_value(text: str) -> str:
    """Stored text as the value of a Logseq ``key:: value`` property line.

    One line, so it adds no property and no block below it, with no live
    macro and no second property on its own line (security review
    2026-10-28-1, O38).
    """
    return logseq_text(text)


def logseq_alias(text: str) -> str:
    """Stored text as one entry of a Logseq ``alias::`` property.

    Logseq splits an alias value on commas, so a comma becomes a space and the
    stored alias stays one alias.
    """
    return logseq_property_value(" ".join(text.replace(",", " ").split()))


_PROPERTY_KEY_UNSAFE = re.compile(r"[^\w:./-]+")

#: Property names Logseq reads as its own: a block's id, its folding, a
#: template, a page's title, alias, tags or icon, and the query and card
#: options. A stored key with one of these names is written prefixed.
_LOGSEQ_RESERVED_KEYS = frozenset(
    {
        "id",
        "collapsed",
        "heading",
        "background-color",
        "template",
        "template-including-parent",
        "title",
        "alias",
        "aliases",
        "tags",
        "icon",
        "public",
        "filters",
        "exclude-from-graph-view",
    }
)
_LOGSEQ_RESERVED_PREFIXES = ("query-", "logseq.", "card-", "hl-", "ls-")


def logseq_property_key(key: str) -> str:
    """A stored property name as the key of a Logseq ``key:: value`` block.

    A name Logseq reads as one of its own properties (``id``, ``collapsed``,
    ``template``, a query option) is written as ``property-<name>``, so a
    stored key cannot give a claim block a second id or change how Logseq
    treats the block (security review 2026-10-28-2, AA32).
    """
    key = _PROPERTY_KEY_UNSAFE.sub("-", without_format_chars(key))
    key = re.sub(r":{2,}", ":", key).strip("-:") or "property"
    folded = key.lower()
    if folded in _LOGSEQ_RESERVED_KEYS or folded.startswith(_LOGSEQ_RESERVED_PREFIXES):
        return f"property-{key}"
    return key


_PAGE_REF_ESCAPES = str.maketrans({"[": "(", "]": ")", "{": "(", "}": ")", "<": "-", ">": "-"})


def logseq_page_ref(text: str) -> str:
    """Stored text as the page name inside a Logseq ``[[…]]`` reference or tag.

    One line, with brackets and braces made parentheses, so the reference
    cannot close early and leave the rest of the name live and holds no
    macro; ``<`` and ``>`` become a dash, as the filename sanitiser writes
    them, ``::`` one colon and a backtick an apostrophe, so the name holds no
    HTML tag, reads as no property and opens no code span (RC17).
    """
    text = _words(text).replace("`", "'").translate(_PAGE_REF_ESCAPES)
    # A run of parentheses (a ``((uuid))`` block reference, or brackets the
    # translation made parentheses) is one, so the name holds no block
    # reference (security review 2026-10-28-2, AA32).
    text = re.sub(r"\({2,}", "(", re.sub(r"\){2,}", ")", text))
    # A name that opens with a colon would make the reference's own bracket the
    # start of a hiccup vector (security review 2026-12-24-1, RE12).
    return re.sub(r"^:", "-", re.sub(r":{2,}", ":", text))


_PLAIN_TAG = re.compile(r"[\w/.-]+(?::[\w/.-]+)*")


def logseq_tag(tag: str) -> str:
    """A stored taxonomy tag as one inline Logseq tag token.

    A plain tag stays ``#tag``; any other is wrapped as ``#[[tag]]`` through
    :func:`logseq_page_ref`, so a space, a line break or a bracket cannot end
    the token and leave the rest of the tag live.
    """
    if _PLAIN_TAG.fullmatch(tag):
        return f"#{tag}"
    return f"#[[{logseq_page_ref(tag)}]]"


# ---------------------------------------------------------------------------
# Anki tab-separated import
# ---------------------------------------------------------------------------


#: Anki's own field syntax: a LaTeX or math block, a sound or speech marker,
#: a MathJax delimiter, and the braces of a cloze. Anki reads these in a
#: field's text whatever the import header says about HTML.
_ANKI_BLOCK = re.compile(r"\[(/?(?:latex|\${1,2}))\]", re.I)
_ANKI_MEDIA = re.compile(r"\[(?=(?:sound|anki):)", re.I)
_ANKI_MATHJAX = re.compile(r"\\(?=[(\[)\]])")


def _inert_anki(text: str) -> str:
    """``text`` with Anki's own markup broken, reading as nearly as written as it can.

    A field has no escape character, so a marker's bracket becomes a
    parenthesis and a space splits the two-character ones (RC16).
    """
    text = _ANKI_MEDIA.sub("(", _ANKI_BLOCK.sub(r"(\1)", text))
    text = _ANKI_MATHJAX.sub(r"\\ ", text)
    return re.sub(r"\{(?=\{)", "{ ", text)


def anki_field(text: str, *, line_separator: str = " ") -> str:
    """Stored text as one field of an Anki tab-separated card line.

    Tabs and line breaks would start another field or another card, so lines
    are joined with ``line_separator`` and tabs become spaces. A field that
    holds a quote or opens with ``#`` is written CSV-quoted, so the importer
    neither reads the quote as the start of a field spanning the separator nor
    the line as a comment. Anki's LaTeX, MathJax, sound and cloze markers are
    broken (:func:`_inert_anki`), so stored text plays and renders nothing.
    """
    text = _inert_anki(without_format_chars(text).replace("\t", " "))
    lines = [" ".join(line.split()) for line in _LINE_BREAKS.split(text)]
    field = line_separator.join(line for line in lines if line)
    if '"' in field or field.startswith("#"):
        return '"' + field.replace('"', '""') + '"'
    return field


def anki_deck(name: str) -> str:
    """A stored name as one segment of an Anki ``#deck:`` path.

    One line, and ``::`` (Anki's sub-deck separator) becomes ``:``, so the
    name adds no deck level and no header line.
    """
    return re.sub(r":{2,}", ":", _words(name))


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------


# A cell a spreadsheet application reads as a formula opens with one of these.
_FORMULA_START = "=+-@\t\r"
_GUARDED_CELL = re.compile(rf"'+[{re.escape(_FORMULA_START)}]")


def csv_cell(value: object) -> str:
    """One cell of a CSV or TSV sheet, inert when a spreadsheet opens the file.

    A cell that opens with ``=``, ``+``, ``-``, ``@``, a tab or a carriage
    return is read as a formula, so it gets a leading apostrophe, which a
    spreadsheet shows as text. A cell that already opens with apostrophes
    before such a character gets one more, so :func:`csv_cell_text` returns
    exactly what was written. Quoting stays the CSV writer's job.
    """
    text = value if isinstance(value, str) else str(value)
    if text.startswith(tuple(_FORMULA_START)) or _GUARDED_CELL.match(text):
        return "'" + text
    return text


def csv_cell_text(cell: str) -> str:
    """The text :func:`csv_cell` was given, read back from a sheet's cell.

    A cell written before the guard existed, or one whose apostrophe a
    spreadsheet dropped on save, is returned unchanged.
    """
    return cell[1:] if _GUARDED_CELL.match(cell) else cell


def csv_row(cells: Iterable[object]) -> list[str]:
    """A sheet row with every cell passed through :func:`csv_cell`."""
    return [csv_cell(cell) for cell in cells]


def identifier(text: str) -> str:
    """A stored id as an identifier token: letters, digits and dashes only.

    For a block id (``^p-…``), a citation (``[^p-…]``) or an anchor. An id
    this SDK mints is a UUID and is unchanged; an imported one cannot carry
    markup into the token.
    """
    return re.sub(r"[^A-Za-z0-9-]", "-", text)
