# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Open record enumerations: read an unknown member, never raise on it.

A record enum is declared **open** or **closed** in the standard. An open enum
may gain a member in a minor version, so an older SDK meets members it does not
know. It reads them instead of raising: the value decodes to a *pseudo-member*
of the enum that carries the raw string verbatim, compares equal to that string,
and is equal to no known member. Nothing rewrites it to a fallback name, so the
newer writer's value survives every column update, display and export.

What an unknown member *means* is not decided here. Each place that reads an
open field falls on the side under which it takes no action against the row and
grants it no credit for a value it cannot read; for most readers that is what a
positive test (``==``, ``in``, SQL ``IN``) already does, since an unknown value
matches no named member. :data:`READER_SITES` registers every such reader with
its side, and ``tests/test_open_enum_readers.py`` fails on a reader of an open
field that is not registered there.

A closed enum keeps raising on an unknown member, through :func:`decode_closed`,
with a message that names the field and the remedy.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import TypeVar

#: The shape an open-enum value must have to be read as an unknown member: an
#: upper-case token of at most 64 characters. Anything else is
#: malformed and still raises, so a corrupted column is never mistaken for a
#: newer writer's member.
TOKEN_PATTERN = r"^[A-Z][A-Z0-9_]*$"
TOKEN_MAX_LENGTH = 64
_TOKEN = re.compile(TOKEN_PATTERN)

_E = TypeVar("_E", bound=StrEnum)


class OpenStrEnum(StrEnum):
    """Base of every record enum declared open.

    ``Enum(value)`` with a value no member holds returns a pseudo-member that
    carries the value, rather than raising. The pseudo-member is not added to
    the enum's members, so iteration, ``__members__`` and the JSON schema list
    the known members only.
    """

    @classmethod
    def _missing_(cls, value: object) -> OpenStrEnum | None:
        if not isinstance(value, str) or not is_token(value):
            return None
        member = str.__new__(cls, value)
        member._name_ = value
        member._value_ = value
        return member


def is_token(value: str) -> bool:
    """Whether ``value`` has the shape of an open-enum member."""
    return len(value) <= TOKEN_MAX_LENGTH and _TOKEN.fullmatch(value) is not None


def is_recognised(member: StrEnum) -> bool:
    """Whether ``member`` is a member this SDK knows (always true for a closed enum)."""
    return member._value_ in type(member)._value2member_map_


def is_unrecognised(member: StrEnum | None) -> bool:
    """Whether ``member`` is an unknown member of an open enum; ``None`` is not."""
    return member is not None and not is_recognised(member)


def display(member: StrEnum) -> str:
    """A member's value for a human, marked when this SDK does not know it."""
    return member.value if is_recognised(member) else f"{member.value} (unknown to this SDK)"


def known_values(enum: type[StrEnum]) -> list[str]:
    """The values of the members this SDK knows, in declaration order."""
    return [m.value for m in enum]


class UnknownClosedMember(ValueError):
    """A stored value is no member of a closed enum.

    A closed enum gains a member only in a major version, so the record came
    from an SDK of another major, or the column was written outside any SDK.
    """

    def __init__(self, field: str, value: object, enum: type[StrEnum]) -> None:
        self.field = field
        self.value = value
        super().__init__(
            f"{field} holds {value!r}, which is not a member of the closed enum "
            f"{enum.__name__} ({', '.join(known_values(enum))}). A closed enum gains a "
            "member only in a major schema version, so the record was written by an "
            "SDK of another major or outside any SDK; upgrade this SDK to read it "
            "."
        )


def decode_known(enum: type[_E], value: str) -> _E:
    """Decode an *input* value, refusing an unknown member with ``ValueError``.

    For values this SDK is about to act on or write (a CLI flag, a request
    field, a model's reply), where an unknown member is a mistake rather than a
    newer writer's record. The SDK never writes a member it does not know.
    """
    member = enum(value)
    if not is_recognised(member):
        raise ValueError(
            f"{value!r} is not a valid {enum.__name__}; valid values are "
            f"{', '.join(known_values(enum))}"
        )
    return member


def decode_closed(enum: type[_E], value: str, field: str) -> _E:
    """Decode a stored value of a closed enum, naming the field when it is unknown."""
    try:
        return enum(value)
    except ValueError:
        raise UnknownClosedMember(field, value, enum) from None


#: The record fields whose enum is declared open, keyed by the
#: field name the registration below and the lint census use.
OPEN_FIELDS: tuple[str, ...] = (
    "status_reason",
    "particle_type",
    "assertion_modality",
    "calibration_source",
    "term_kind",
    "relation_type",
    "created_by",
)

#: The members every record enum held when the open-enum convention shipped
#: (§8): the open enums first, then the closed ones.
#: ``tests/test_open_enum_baseline.py`` and ``release_publish.py --publish`` read
#: it (the script as a literal, without importing the SDK). A closed enum's
#: members never change within a major; an open enum may gain one only after the
#: ``OPEN_ENUMS_SINCE`` release (``core/schema.py``) is on PyPI.
RECORD_ENUM_BASELINE: dict[str, tuple[str, ...]] = {
    # open
    "StatusReason": (
        "RETRACTED_DEPENDENCY",
        "CORPUS_ENTRY_MISSING",
        "TRUST_DEMOTED",
        "LOWER_TRUST_SOURCE",
        "SUPERSEDED_BY_REINDEX",
        "VALIDITY_EXPIRED",
        "CONFLICT_RESOLVED",
        "CONFLICT_PENDING",
        "EXPLICIT_RETRACTION",
        "SOURCE_RETRACTED",
        "EXPLICIT_SUPERSESSION",
        "DOCUMENT_SUPERSEDED",
        "SUPERSEDED_BY_UPDATE",
        "SUPERSEDED_BY_REANCHOR",
        "DUPLICATE_MERGED",
    ),
    "ParticleType": ("CLAIM", "REVIEW", "NARRATIVE", "ACTION", "ANNOTATION"),
    "AssertionModality": ("FALSIFIABLE", "EVALUATIVE", "EXPERIENTIAL", "CONSTITUTIVE"),
    "CalibrationSource": (
        "EXTRACTOR_DIRECT",
        "AGENT_ASSERTED",
        "CALIBRATED_BENCHMARK",
        "HUMAN_REVIEW",
        "DERIVED",
        "IMPORTED",
    ),
    "TermKind": ("URI", "TOKEN", "LITERAL"),
    "RelationType": (
        "CO_EVIDENTIAL",
        "PART_OF",
        "SEQUENCE_IN",
        "ENDORSES",
        "DISPUTES",
        "CONTRADICTS",
        "BOOSTS",
        "QUOTES",
        "REPLIES_TO",
        "MENTIONS",
    ),
    "RelationCreatedBy": (
        "EXTRACTOR_DIRECT",
        "HUMAN_REVIEW",
        "AUTO_CLUSTER_V1",
        "MANUAL_CLI",
        "LLM_JUDGE",
        "EXACT_DUPLICATE",
        "REREAD_DUPLICATE",
        "OBSERVER_DIVERGENCE",
        "AGENT_ASSERTED",
    ),
    # closed
    "Status": ("ACTIVE", "SUPERSEDED", "RETRACTED", "PROVENANCE_STALE", "INCONSISTENCY"),
    "UncertaintyNature": ("ALEATORY", "EPISTEMIC"),
    "ValidKind": ("EVENT", "STATE"),
    "CanonicalForm": ("PROSE", "STRUCTURED"),
    "ProvenanceRefType": ("SOURCE", "PARTICLE", "AGENT"),
    "Mutability": ("APPEND_ONLY", "MUTABLE", "STABLE", "EPHEMERAL"),
    "FetchPolicy": ("LAZY", "NEVER"),
    "WarcRecordType": ("RESPONSE", "REVISIT", "ABSENT"),
    "ExtractionStatus": ("PENDING", "IN_PROGRESS", "COMPLETE", "FAILED"),
    "PolicyProvenance": ("OPERATOR_DIRECT", "REVIEWER_DERIVED", "REGISTRY_ENDORSED"),
    "SourceRefType": ("SOURCE_TYPE", "CORPUS_ENTRY", "AUTHOR"),
}

#: The record enums declared open, by class name.
OPEN_ENUMS: tuple[str, ...] = (
    "StatusReason",
    "ParticleType",
    "AssertionModality",
    "CalibrationSource",
    "TermKind",
    "RelationType",
    "RelationCreatedBy",
)

#: How a reader of an open field treats an unknown member.
#:
#: ``positive``  a positive test: an unknown value matches no named member, and
#:               the non-matching branch takes no action against the row.
#: ``inside``    an unknown value is read as a member of the set, because the
#:               non-matching branch is the one that acts: the listed
#:               exceptions.
#: ``protected`` an unknown value is read as the protected side of a guard.
#: ``own``       the reader sees only values this SDK itself produced (a
#:               candidate before it is written, a member the code passes),
#:               so it never meets an unknown member.
#: ``report``    a display, count or label: it shows or counts the raw value
#:               and decides nothing.
#: ``input``     the reader decodes a value this SDK is about to act on or write
#:               (a flag, a request field, a model's reply) and refuses an
#:               unknown member through :func:`decode_known`.
#: ``decode``    the reader decodes a stored or exchanged record, keeping an
#:               unknown member as a pseudo-member.
SIDES: frozenset[str] = frozenset(
    {"positive", "inside", "protected", "own", "report", "input", "decode"}
)

#: Every reader of an open field, by ``"module:qualname"`` site, with its side
#: per field. ``tests/test_open_enum_readers.py`` finds the
#: readers by walking the source and fails on one missing here.
READER_SITES: dict[str, dict[str, str]] = {
    "particles.api.app:get_narrative": {"particle_type": "positive"},
    "particles.api.cli.corpus:_corpus_list": {"particle_type": "positive"},
    "particles.api.cli.corpus:_render_corpus_entry_detail": {"particle_type": "positive"},
    "particles.api.cli.links:_links_list": {"relation_type": "positive"},
    "particles.api.cli.particle:_particle_narrative": {"particle_type": "positive"},
    "particles.api.cli.particle:_render_particle_detail": {"particle_type": "report"},
    "particles.benchmark.modality.metrics:false_non_falsifiable_rate": {
        "assertion_modality": "own"
    },
    "particles.benchmark.modality.runner:run_modality_benchmark": {"particle_type": "own"},
    "particles.benchmark.observer.runner:_explain": {"status_reason": "report"},
    "particles.benchmark.observer.runner:_extract_attributed": {"status_reason": "report"},
    "particles.benchmark.observer.runner:_run_world": {
        "created_by": "report",
        "relation_type": "report",
    },
    "particles.core.conflict_review:decide_demotion": {"status_reason": "positive"},
    "particles.core.conflict_review:is_quarantined": {"status_reason": "positive"},
    "particles.core.conflict_review:retirement_kind": {"status_reason": "report"},
    "particles.core.held_release:is_generation_hold": {"status_reason": "positive"},
    "particles.core.held_release:qualifies": {"status_reason": "positive"},
    "particles.core.modality:ModalityReading.adjudicable": {"assertion_modality": "positive"},
    "particles.core.modality:_lens_reading": {"assertion_modality": "positive"},
    "particles.core.modality:diverges": {"assertion_modality": "report"},
    "particles.core.modality:effective_modality": {"assertion_modality": "positive"},
    "particles.core.schema:ClaimTerm._check_literal_qualifiers": {"term_kind": "positive"},
    "particles.core.schema:StructuredClaim._check_term_positions": {"term_kind": "positive"},
    "particles.core.schema:is_truth_apt": {"assertion_modality": "positive"},
    "particles.core.scoring.source_key:_one_voice_per_agent": {"calibration_source": "inside"},
    "particles.core.status:validate_born_demoted": {"status_reason": "own"},
    "particles.core.vocabulary_report:canonical_form": {"term_kind": "report"},
    "particles.core.vocabulary_report:object_shape": {"term_kind": "report"},
    "particles.exporters.logseq.vault:export_vault": {"particle_type": "positive"},
    "particles.exporters.obsidian.vault:export_vault": {"particle_type": "positive"},
    "particles.extraction.general:_parse_extraction_reply": {"relation_type": "own"},
    "particles.extraction.structure:_parse_term": {"term_kind": "own"},
    "particles.extraction.structure:bind_subject_id": {"term_kind": "own"},
    "particles.git_remote.replay:_Replayer.note_successors": {"status_reason": "decode"},
    "particles.extraction.subject_scope:subject_expected": {"particle_type": "positive"},
    "particles.ingest.candidate_dedup:_is_dedupable": {"particle_type": "own"},
    "particles.ingest.duplicate_suppression:is_judgment_retired": {"status_reason": "inside"},
    "particles.ingest.duplicate_suppression:is_pending_hold": {"status_reason": "positive"},
    "particles.ingest.narrative_merge:collapse_narratives": {"particle_type": "own"},
    "particles.ingest.narrative_merge:narrative_labels": {"particle_type": "own"},
    "particles.ingest.pipeline:_gather_candidate_pairs": {"assertion_modality": "own"},
    "particles.ingest.retirement_cap:admits_retirement": {"calibration_source": "protected"},
    "particles.ingest.structure_edges:plan_structure_edges": {"particle_type": "own"},
    "particles.ingest.update_supersession:is_extractor_asserted": {
        "calibration_source": "protected"
    },
    "particles.ingest.update_supersession:own_assertion_order": {"calibration_source": "positive"},
    "particles.interchange.codec:_claim_term_from_json": {"term_kind": "decode"},
    "particles.interchange.codec:from_unit": {
        "assertion_modality": "decode",
        "calibration_source": "decode",
        "particle_type": "decode",
        "status_reason": "decode",
    },
    "particles.interchange.store:_claimed_routing": {"assertion_modality": "protected"},
    "particles.mcp.memory_compat.graph:_facade_record": {"calibration_source": "positive"},
    "particles.mcp.memory_compat.graph:_migration_candidates": {"calibration_source": "positive"},
    "particles.mcp.tools.write:_parse_relation": {"relation_type": "input"},
    "particles.operations.abstraction:is_derived": {"calibration_source": "positive"},
    "particles.operations.agent_write:_agent_owns_calibration": {"calibration_source": "positive"},
    "particles.operations.agent_write:_agent_relation_type": {"relation_type": "input"},
    "particles.operations.agent_write:_ownership_refusal": {
        "calibration_source": "protected",
        "particle_type": "positive",
    },
    "particles.operations.agent_write:_map_result": {"status_reason": "report"},
    "particles.operations.agent_write:link_particles": {"relation_type": "input"},
    "particles.operations.agent_write:unlink_beliefs": {"created_by": "positive"},
    "particles.operations.contradiction_disclosure:run_disclosure.member_state": {
        "status_reason": "inside"
    },
    "particles.operations.curation.precision:classify_event": {"relation_type": "positive"},
    "particles.operations.curation.demotion:build_demotion_brief": {"status_reason": "positive"},
    "particles.operations.curation.rulings:split_pair": {"status_reason": "positive"},
    "particles.operations.curation.session:_demotion_live": {"status_reason": "positive"},
    "particles.operations.curation.unexamined:examined": {"calibration_source": "positive"},
    "particles.operations.held_release:qualifying_records": {"status_reason": "positive"},
    "particles.operations.links_suggest:plan_unmerge_group": {"status_reason": "positive"},
    "particles.operations.lint.contradictions:_check_recorded_contradictions": {
        "created_by": "report"
    },
    "particles.operations.lint.coverage:_check_orphans": {"particle_type": "positive"},
    "particles.operations.lint.lineage:_check_lineage_gaps": {"status_reason": "positive"},
    "particles.operations.lint.retirement:_check_undated_retirements": {"status_reason": "report"},
    "particles.operations.lineage:_states": {"status_reason": "decode"},
    "particles.operations.loaded_status:names": {"status_reason": "report"},
    "particles.operations.loaded_status:render_loaded_retired": {"status_reason": "positive"},
    "particles.operations.modality:pending_grants": {"assertion_modality": "decode"},
    "particles.operations.modality:regenerate_modality": {"assertion_modality": "protected"},
    "particles.operations.narrative_synthesis:synthesize_narrative": {"particle_type": "positive"},
    "particles.operations.paraphrases:_winner_usable": {"status_reason": "positive"},
    "particles.operations.query.as_of:RetirementIndex.resolve": {"status_reason": "positive"},
    "particles.operations.query.as_of:is_never_believed": {"status_reason": "positive"},
    "particles.operations.query.grounding:composed_particles": {"particle_type": "positive"},
    "particles.operations.query.main:_confidence_note": {"calibration_source": "inside"},
    "particles.operations.query.main:_expand_narratives": {"particle_type": "positive"},
    "particles.operations.query.main:_gather_scored": {"assertion_modality": "positive"},
    "particles.operations.query.main:_rank_score": {"particle_type": "positive"},
    "particles.operations.query.respond:_generate_response": {"particle_type": "positive"},
    "particles.operations.query.structural:_candidate_claims": {"assertion_modality": "positive"},
    "particles.operations.query.structural:_predicates_listing": {"term_kind": "decode"},
    "particles.operations.query.structural:structural_query_federated": {"term_kind": "decode"},
    "particles.operations.query.window:_default_filters": {"assertion_modality": "positive"},
    "particles.operations.rank_lift_monitor:retained_credit": {"status_reason": "report"},
    "particles.operations.reanchor:_is_restatement": {"status_reason": "inside"},
    "particles.operations.reindex:_reanchored_ids": {"status_reason": "inside"},
    "particles.operations.restated_links:_removed_pairs": {"relation_type": "positive"},
    "particles.operations.retirement_notice:gather_retirement_sources": {
        "status_reason": "positive"
    },
    "particles.operations.retirement_restore:check_restorable": {"status_reason": "positive"},
    "particles.operations.retirement_restore:retired_as_unexamined": {"status_reason": "positive"},
    "particles.operations.retirement_restore:reanchored_by": {"status_reason": "positive"},
    "particles.operations.subject_relink:plan_gated_relink": {"particle_type": "decode"},
    "particles.render.markdown:render_contested_callout": {"relation_type": "positive"},
    "particles.render.markdown:render_particles": {"relation_type": "positive"},
    "particles.render.markdown:render_stance_callout": {"relation_type": "positive"},
    "particles.store.lens_store:_to_definition": {"assertion_modality": "decode"},
    "particles.store.observer_scope_join:_co_evidential_groups": {
        "created_by": "positive",
        "relation_type": "positive",
    },
    "particles.store.particle_store:<module>": {"particle_type": "own"},
    "particles.store.particle_store:ParticleRow.to_model": {
        "assertion_modality": "decode",
        "calibration_source": "decode",
        "particle_type": "decode",
        "status_reason": "decode",
    },
    "particles.store.particle_store:_born_demoted_update_retirements": {
        "status_reason": "positive"
    },
    "particles.store.particle_store:_carries_unrecognised_member": {
        "assertion_modality": "report",
        "calibration_source": "report",
        "particle_type": "report",
        "status_reason": "report",
    },
    "particles.store.particle_store:_event_recorded_demotions": {"status_reason": "positive"},
    "particles.store.particle_store:_stamped_update_retirements": {"status_reason": "positive"},
    "particles.store.particle_store:count_active_particles_without_embedding": {
        "particle_type": "positive"
    },
    "particles.store.particle_store:get_active_derived_particles": {
        "calibration_source": "positive"
    },
    "particles.store.particle_store:get_active_narratives": {"particle_type": "positive"},
    "particles.store.particle_store:get_active_particles_for_chunk_hash": {
        "status_reason": "positive"
    },
    "particles.store.particle_store:get_cascade_closed_record_ids": {"particle_type": "positive"},
    "particles.store.particle_store:get_modality_records": {"assertion_modality": "decode"},
    "particles.store.particle_store:get_particles_by_content_hashes_and_state": {
        "status_reason": "inside"
    },
    "particles.store.particle_store:get_recorded_demotions": {"status_reason": "positive"},
    "particles.store.particle_store:get_retraction_anchors": {"status_reason": "positive"},
    "particles.store.particle_store:list_active_particles_without_embedding": {
        "particle_type": "positive"
    },
    "particles.store.particle_store:set_modality_record": {"assertion_modality": "decode"},
    "particles.store.particle_store:update_particle_status": {"status_reason": "positive"},
    "particles.store.relation_store:ParticleRelationRow.to_model": {
        "created_by": "decode",
        "relation_type": "decode",
    },
    "particles.store.relation_store:delete_relation": {"created_by": "own", "relation_type": "own"},
    "particles.store.relation_store:get_all_relations": {"relation_type": "own"},
    "particles.store.relation_store:get_co_evidential_group": {"relation_type": "positive"},
    "particles.store.relation_store:get_co_evidential_parts": {"relation_type": "positive"},
    "particles.store.relation_store:get_incoming": {"relation_type": "own"},
    "particles.store.relation_store:get_outgoing": {"relation_type": "own"},
    "particles.store.relation_store:get_relations_for_particle": {"relation_type": "own"},
    "particles.store.relation_store:is_verdict_link": {"created_by": "inside"},
    "particles.store.relation_store:remove_particle_from_relations": {"relation_type": "inside"},
    "particles.store.subject_store:_active_claim_count_subquery": {"particle_type": "positive"},
    "particles.store.subject_store:get_particle_count_for_subject": {"particle_type": "positive"},
}
