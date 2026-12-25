# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The shapes a store record id takes in prose, and whether a name is one.

A particle is named in text by its display id (``p-`` and eight hex digits),
by its full UUID, or by a bare eight-hex-digit prefix; a corpus entry by the
same UUID shapes. A belief that mentions another belief by id is a statement
about a record, never about a real-world entity, so such a name must never
become a Subject (it did: 913 Subjects in one store, carrying 2,181 beliefs).

:func:`is_record_id_name` is the one predicate every subject-naming path asks.
Pure: no store, no I/O.
"""

from __future__ import annotations

import re

#: A particle's display id: ``p-`` and the first eight hex digits of its UUID.
DISPLAY_ID = r"p-[0-9a-f]{8}"
#: A full record UUID (particles and corpus entries share the shape).
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"

# The whole name is a record id: a display id, a UUID with or without a
# ``p-`` / ``p:`` display prefix, or a ``p:`` short id (the older CLI form).
_PREFIXED_OR_UUID = re.compile(rf"(?:p[-:])?{UUID}|p[-:][0-9a-f]{{8}}", re.IGNORECASE)

# A bare eight-hex-digit prefix, lowercase as ids are printed, holding at least
# one digit and one hex letter (the commit rule in ``work_fold``), so an
# eight-digit number or date is spared. Such a token is a particle or
# corpus-entry prefix or a short commit hash, and none of those is a Subject.
_BARE_PREFIX = re.compile(r"[0-9a-f]{8}")
_HAS_DIGIT = re.compile(r"\d")
_HAS_HEX_LETTER = re.compile(r"[a-f]")

#: Everything that decides :func:`is_record_id_name`'s verdict, for a caller
#: that digests its rules (the subject gate's component record).
RULE_TEXTS: tuple[str, ...] = (
    _PREFIXED_OR_UUID.pattern,
    _BARE_PREFIX.pattern,
    _HAS_DIGIT.pattern,
    _HAS_HEX_LETTER.pattern,
)


def is_record_id_name(name: str) -> bool:
    """Whether ``name``, whole, is a particle or corpus-entry id and so no Subject.

    Matches an eight-hex display id with a ``p-`` or ``p:`` prefix
    (``p-26e4eca9``), a full UUID with or without that prefix, both in any
    letter case, and a bare lowercase ``26e4eca9`` that holds both a digit and
    a hex letter. A bare upper-case eight-hex token is not matched: the store
    prints ids in lower case, and an upper-case one is more often a code or a
    key. Surrounding whitespace and backticks are ignored. A name that only
    *contains* an id (``belief p-26e4eca9``) is not matched.
    """
    s = name.strip().strip("`").strip()
    if _PREFIXED_OR_UUID.fullmatch(s):
        return True
    return bool(_BARE_PREFIX.fullmatch(s) and _HAS_DIGIT.search(s) and _HAS_HEX_LETTER.search(s))
