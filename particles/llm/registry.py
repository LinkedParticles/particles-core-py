# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The ``CompletionProvider`` port and per-purpose provider selection.

Every chat/completion call in the SDK goes through this port rather than
reaching for a provider SDK directly. The port mirrors the extractor /
exporter plugin pattern: a ``Protocol`` plus a small
registry that resolves the concrete adapter from config.

Completion has distinct *purposes* with different cost/quality trade-offs
(``LLMPurpose``); the operator can route each purpose to a different provider
and model — e.g. high-volume ``extraction`` on a cheap local model while
``synthesis`` stays on a hosted one. Selection lives in ``config.llm``
(``LLMConfig``); credentials/endpoints resolve through ``particles/secrets.py``.

``complete()`` is the one-line convenience every call site uses::

    text = await complete("extraction", prompt, max_tokens=8192)

``max_tokens`` is supplied per call (it is genuinely per-call: 8192 for an
extraction pass, 16 for the benchmark judge), so it is *not* part of the
config selection — only the (provider, model) pairing is.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from particles.egress import ANTHROPIC_HOST, EgressRefused, current_policy, host_port
from particles.llm.batch_budget import current_batch_wait_budget
from particles.llm.replay import maybe_wrap
from particles.llm.usage import current_purpose, purpose_scope
from particles.secrets import get_anthropic_base_url_optional

if TYPE_CHECKING:
    from particles.config import ProviderSelection

log = logging.getLogger(__name__)

# The completion purposes. The string values match the field names on
# ``LLMConfig`` so ``LLMConfig.for_purpose`` is a plain ``getattr``.
# ``benchmark_answer`` is the memory-benchmark *answering* model —
# distinct from ``benchmark`` (the judge) so the two can be routed and pinned
# independently; the runner enforces one resolved answer model across the QA
# conditions.
LLMPurpose = Literal[
    "extraction",
    "semantic_lint",
    "query_response",
    "synthesis",
    "benchmark",
    "benchmark_answer",
    "abstraction",
    "verification",
    "subject_resolution",
    "use_judge",
    "group_title",
]


class CompletionError(RuntimeError):
    """Raised by an adapter when a completion cannot be produced.

    A call site catches this (and any provider-SDK exception) and applies its
    own purpose-specific fallback — extraction records a quality note, the
    contradiction check returns ``False``, query concatenates particle
    contents, and so on. The port never decides the fallback; it only reports
    that no usable text came back.
    """


class PlaintextKeyRefused(CompletionError, ValueError):
    """A provider key was refused over non-loopback ``http://``, before any request.

    The provider-key counterpart of the engine client's ``PlaintextTokenRefused``:
    raised by the OpenAI-compatible adapter for an entry's key
    (N12, SECURITY_REVIEW_20261024-1) and by the shared Anthropic client for
    ``ANTHROPIC_API_KEY`` (security review 2026-10-25, Q14). A ``ValueError``
    too, so a caller that fails fast on a missing key reports this the same way.
    """


class PurposeRefused(CompletionError, EgressRefused):
    """The purpose's endpoint is refused by ``network.egress``.

    Raised by :func:`get_provider` before any adapter is built, so no SDK retry
    loop runs and nothing is sent. It is a :class:`CompletionError`, so every
    call site's existing fallback applies, and an
    :class:`~particles.egress.EgressRefused`, so a caller can tell a policy from
    an outage. The purpose is unavailable, never rerouted: a fallback to another
    provider would falsify the extraction-model stamp.
    """

    def __init__(self, purpose: str, host: str, port: int | None, posture: str) -> None:
        EgressRefused.__init__(self, host, port, f"llm purpose {purpose}", posture)
        self.llm_purpose = purpose


class EmptyCompletionError(CompletionError):
    """The provider replied, but the reply carried no usable text.

    The narrow, *deterministic* half of :class:`CompletionError`: the call
    reached the model and came back HTTP-200, yet there is no text to return —
    an extended-thinking model that spent its whole ``max_tokens`` budget
    before emitting an answer block, a refusal, or an endpoint whose
    ``finish_reason: length`` truncated the reply to nothing. It is a subclass,
    so every existing ``except CompletionError`` still catches it unchanged.

    Why it is worth naming apart from a transport failure: retrying an
    identical call at an identical budget reproduces it, so a call site that
    retries transient errors must *not* retry this one — the fix is a bigger
    budget, and the operator has to be told which of the two they are looking
    at. The memory benchmark's excluded-call disclosure splits its two counts
    on exactly this distinction.
    """


class CompletionRefused(CompletionError):
    """The model declined the request: its safety classifiers refused the content.

    A judgement about the content by one model, not a transport failure, so it
    is neither an :class:`EmptyCompletionError` nor transient: the same bytes
    sent to the same model are refused again, and a larger budget changes
    nothing, so no call site re-issues it. It is a
    :class:`CompletionError`, so every existing fallback still applies.
    ``provider_model`` is the pairing that refused, and
    ``category`` the provider's refusal category when it reports one.
    """

    def __init__(self, message: str, *, provider_model: str, category: str | None = None) -> None:
        super().__init__(message)
        self.provider_model = provider_model
        self.category = category


class RequestFailure(StrEnum):
    """Why one request of a :func:`complete_many` set came back ``None``.

    The many-request twin of the split between :class:`CompletionError` and
    :class:`EmptyCompletionError`. A caller that retries a budget failure at a
    larger budget must not retry everything that came back ``None``: an
    errored or expired batch entry is not a budget problem, and re-submitting
    it re-buys the wait that already failed.
    """

    UNAVAILABLE = "unavailable"
    """No reply: the request errored, expired or was cancelled, or the call failed."""
    EMPTY = "empty"
    """The model replied with no text: a reply that spent its whole ``max_tokens``
    before the answer (a thinking model). The same request at the same budget
    tends to reproduce it."""
    REFUSED = "refused"
    """The model declined the request (``stop_reason=refusal``). Terminal: never
    retried at a larger budget nor re-queued."""


@dataclass(frozen=True)
class VisionImage:
    """An image to include in a multimodal completion call.

    ``media_type`` is an IANA image type (``"image/png"``, ``"image/jpeg"``);
    ``data`` is the raw image bytes — the adapter base64-encodes for transport.
    A provider whose model cannot accept image input raises
    :class:`CompletionError` when ``images`` is non-empty rather than silently
    dropping them, so a mis-configured (non-multimodal) provider fails loudly.
    """

    media_type: str
    data: bytes


@dataclass(frozen=True)
class CompletionRequest:
    """One independent unit of work in a :func:`complete_many` call.

    ``system`` is per-request rather than shared across the batch because the
    trusted-instruction turn often carries per-call state — most importantly
    the F3 data-fence nonce, which is regenerated per probe so a crafted claim
    in one request cannot close the fence in another. Everything genuinely
    uniform across the batch (``max_tokens``, ``response_schema``) stays a
    keyword argument on the call.

    ``cache_prefix`` is an optional leading slice of the system turn
    to mark as a cache boundary. The *effective* system the model sees is
    ``cache_prefix + system`` (content-preserving); the only difference is where
    the prompt-cache boundary falls. An adapter that supports prompt caching (the
    Anthropic adapter) sends it as a cached system block; every other adapter
    concatenates it and ignores the caching, so the return contract is unchanged.
    ``None`` (default) is exactly today's behaviour.
    """

    prompt: str
    system: str | None = None
    cache_prefix: str | None = None


@runtime_checkable
class CompletionProvider(Protocol):
    """A chat/completion model behind one port.

    Two adapter kinds ship: ``AnthropicProvider`` (the native SDK)
    and ``OpenAICompatProvider`` (any OpenAI-compatible endpoint — hosted or
    local, instantiated per named ``llm.providers`` entry), selected per
    purpose by a ``config.llm`` change with no call-site edits.
    """

    @property
    def provider_model(self) -> str:
        """``"<provider>:<model>"`` — the calibration / disclosure key."""
        ...

    async def complete(
        self,
        prompt: str,
        *,
        max_tokens: int,
        system: str | None = None,
        temperature: float | None = None,
        images: Sequence[VisionImage] | None = None,
        response_schema: dict[str, Any] | None = None,
        cache_prefix: str | None = None,
        **opts: object,
    ) -> str:
        """Return the model's text completion for ``prompt``.

        When ``images`` is supplied, they are sent alongside the
        prompt as a multimodal request; a provider whose model is not
        vision-capable raises :class:`CompletionError`. ``cache_prefix``
        marks a leading slice of the system turn as a prompt-cache
        boundary; the effective system is ``cache_prefix + system`` and an
        adapter MAY cache it (the Anthropic adapter does) or MAY ignore the
        marker and concatenate (every other adapter). ``response_schema``
        is the JSON Schema of the reply the
        caller will parse — advisory: an adapter MAY enforce it (the
        ``LocalProvider`` sends OpenAI-style ``response_format`` when
        ``structured_output`` on the named entry is ``"auto"``/``"strict"``) and MAY ignore it (the
        ``AnthropicProvider`` does in v1); the return contract stays plain
        text either way. Raises :class:`CompletionError` (or a provider-SDK
        exception) on failure or when the response carries no text — callers
        translate that into their own fallback.
        """
        ...


@runtime_checkable
class BatchCompletionProvider(Protocol):
    """A provider that can run many independent completions as one job.

    An **optional capability**, deliberately not folded into
    :class:`CompletionProvider`: batch submission is a property of a hosted
    provider's API surface, not of completion itself, and the
    ``LocalProvider`` has no equivalent. :func:`complete_many` duck-types on
    this protocol and falls back to sequential :meth:`CompletionProvider.complete`
    calls for any provider that does not implement it, so a new adapter opts
    in by adding the method and opts out by doing nothing.

    The return contract is ``list[str | None]``, **positionally aligned with
    the requests** and never short: a batch is a set of independent units of
    work, and one request that errored, was cancelled, or expired must not
    discard the answers to the others. ``None`` is that per-request failure,
    which every existing call site already handles as "probe unavailable".
    """

    async def complete_many(
        self,
        requests: Sequence[CompletionRequest],
        *,
        max_tokens: int,
        temperature: float | None = None,
        response_schema: dict[str, Any] | None = None,
        **opts: object,
    ) -> list[str | None]:
        """Run ``requests`` as one batch job, returning per-request results.

        Raises :class:`CompletionError` (or a provider-SDK exception) when the
        *job* could not be run at all — a submission the provider rejected, an
        expired credential. A job that ran but whose individual requests failed
        reports those as ``None`` entries, not as an exception.

        An adapter that can tell *why* a request failed accepts a
        ``failures_out: list[RequestFailure | None]`` keyword and extends it
        positionally (``None`` for a request that returned text). One that
        cannot leaves it alone, and the caller reads every ``None`` as
        :attr:`RequestFailure.UNAVAILABLE`, the reading that retries nothing.
        """
        ...


# ---------------------------------------------------------------------------
# Adapter-kind registry — the plugin-registry house style:
# a lazily-built keyed factory, one registration line per
# wire protocol. See particles/llm/AGENTS.md for the two-file procedure.
# ---------------------------------------------------------------------------

#: (provider_name, model) → a constructed provider. ``provider_name`` is the
#: ``llm.providers`` entry name the instance reads its config from (the native
#: ``anthropic`` adapter ignores it — its client/config live on the SDK seam).
AdapterFactory = Callable[[str, str], CompletionProvider]

_adapters: dict[str, AdapterFactory] | None = None


def _make_adapters() -> dict[str, AdapterFactory]:
    # defer: lazy-init — adapter modules are imported inside the factories so
    # building the kind map costs nothing until a provider is constructed, and
    # a broken adapter module cannot cascade-fail registry import (AGENTS.md
    # § Deferred imports, case 2; the extraction/exporter registries' pattern).
    def _anthropic(name: str, model: str) -> CompletionProvider:
        from particles.llm.adapters.anthropic import AnthropicProvider

        return AnthropicProvider(model=model)

    def _openai_compat(name: str, model: str) -> CompletionProvider:
        from particles.llm.adapters.openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(name=name, model=model)

    return {
        "anthropic": _anthropic,
        "openai_compat": _openai_compat,
        # Register new adapter kinds here
    }


def _get_adapters() -> dict[str, AdapterFactory]:
    """Return the kind-keyed adapter factory map (cached after first call)."""
    global _adapters
    if _adapters is None:
        _adapters = _make_adapters()
    return _adapters


def adapter_kinds() -> frozenset[str]:
    """The registered adapter-kind names.

    ``LLMConfig`` does not validate against this set: an unknown kind fails
    when :func:`get_provider` builds the provider.
    """
    return frozenset(_get_adapters())


#: Scoped per-purpose provider overrides. A ``ContextVar`` so an
#: override is visible to every task spawned inside the ``with`` block and to
#: nothing outside it — concurrent callers never see each other's routing.
_OVERRIDES: ContextVar[Mapping[LLMPurpose, CompletionProvider] | None] = ContextVar(
    "particles_llm_provider_overrides", default=None
)


@contextlib.contextmanager
def override_providers(
    overrides: Mapping[LLMPurpose, CompletionProvider],
) -> Iterator[None]:
    """Route the named purposes to in-process providers for the block's duration.

    A supported port feature, not a test seam: the memory-rot benchmark's
    ``oracle`` arm routes ``semantic_lint`` to a scripted
    ground-truth provider so the real §6.6 ladder runs end to end with no paid
    call, and routes every other purpose to a refusing provider so an
    unexpected call fails loudly instead of billing. Nested blocks merge, the
    inner mapping winning; config is never touched, so ``reset_config()`` and
    concurrent callers are unaffected.
    """
    current = _OVERRIDES.get() or {}
    token = _OVERRIDES.set({**current, **overrides})
    try:
        yield
    finally:
        _OVERRIDES.reset(token)


#: The config knob that sets a purpose's output budget, where one exists. Every
#: other purpose's call sites pass a budget fixed in code.
_BUDGET_KNOBS: Mapping[str, str] = {
    "extraction": "extraction.max_tokens",
    "query_response": "query.answer_max_tokens",
    "verification": "audit.verify_max_tokens",
    "subject_resolution": "subjects.wikidata_judge_max_tokens",
}


def budget_hint() -> str:
    """How to raise the output budget of the completion in flight, named by its purpose.

    An adapter appends this to its truncation warning. The purpose is the one
    the registry's entry points scoped the call with (:func:`purpose_scope`),
    so a truncated contradiction probe no longer tells the operator to raise
    ``extraction.max_tokens``.
    """
    purpose = current_purpose()
    if purpose is None:
        return "raise the call site's token budget"
    knob = _BUDGET_KNOBS.get(purpose)
    if knob is not None:
        return f"raise {knob} (llm purpose {purpose})"
    return (
        f"the llm purpose {purpose} call site sets this budget in code, not in "
        f"config; a model that writes past it needs a larger call-site budget"
    )


def purpose_endpoint(purpose: str) -> tuple[str, int | None, str]:
    """``(host, port, provider name)`` the purpose's configured provider connects to."""
    from particles.config import get_config

    return selection_endpoint(get_config().llm.for_purpose(purpose))


def selection_endpoint(selection: ProviderSelection) -> tuple[str, int | None, str]:
    """``(host, port, provider name)`` a provider selection connects to.

    Reads config only. The Anthropic route honours ``ANTHROPIC_BASE_URL``, the
    SDK's own override, so the answer names where the SDK would really connect.
    """
    from particles.config import get_config

    if selection.provider == "anthropic":
        base = get_anthropic_base_url_optional()
        if base:
            host, port = host_port(base)
            return host, port, "anthropic"
        return ANTHROPIC_HOST[0], ANTHROPIC_HOST[1], "anthropic"
    entry = get_config().llm.providers.get(selection.provider)
    if entry is None:
        return "", None, selection.provider
    host, port = host_port(entry.base_url)
    return host, port, selection.provider


def purpose_allowed(purpose: str) -> bool:
    """Whether ``network.egress`` lets ``purpose`` reach its provider."""
    policy = current_policy()
    if not policy.refusing:
        return True
    overrides = _OVERRIDES.get()
    if overrides is not None and purpose in overrides:
        return True
    host, port, _ = purpose_endpoint(purpose)
    return policy.allows(host, port)


def get_provider(purpose: LLMPurpose) -> CompletionProvider:
    """Resolve the provider configured for ``purpose``.

    A scoped :func:`override_providers` entry for ``purpose`` wins over config.
    Inside a :func:`~particles.llm.replay.replay_scope` the config-resolved
    provider is wrapped in the replay cache; an override is not,
    since a scripted provider costs nothing to call again. Inside a
    :func:`~particles.llm.call_meter.metered_calls` scope either one is charged
    to the scope's meter, once per completion.

    ``provider: "anthropic"`` selects the native-SDK adapter directly; any
    other name is an ``llm.providers`` entry whose ``adapter`` field picks
    the factory from the kind registry. Reads config at call time (never
    captured at import) so ``reset_config()`` is honoured. A fresh adapter
    is constructed per call; adapters are cheap handles over cached clients,
    so this is not a hot-path cost.
    """
    # Deferred import: cycle break, since call_meter imports this module's
    # CompletionError and CompletionProvider.
    from particles.llm.call_meter import metered_provider

    overrides = _OVERRIDES.get()
    if overrides is not None and purpose in overrides:
        return metered_provider(overrides[purpose])

    policy = current_policy()
    if policy.refusing:
        host, port, _ = purpose_endpoint(purpose)
        if not policy.allows(host, port):
            raise PurposeRefused(purpose, host, port, policy.posture)
    return metered_provider(maybe_wrap(purpose, _resolve_from_config(purpose)))


def _resolve_from_config(purpose: LLMPurpose) -> CompletionProvider:
    """The adapter ``config.llm`` routes ``purpose`` to (the body of :func:`get_provider`)."""
    from particles.config import get_config

    selection = get_config().llm.for_purpose(purpose)
    return provider_for_selection(selection, context=f"llm purpose {purpose!r}")


def provider_for_selection(
    selection: ProviderSelection, *, context: str = "provider selection"
) -> CompletionProvider:
    """The adapter for a ``(provider, model)`` selection, built the way config routes one.

    The construction half of :func:`get_provider`, with no purpose and no egress
    check, for a caller that routes a selection it was handed through
    :func:`override_providers` (a benchmark pinning one model). An
    override is never checked against ``network.egress``, so such a caller
    checks :func:`selection_endpoint` itself. ``context`` names the selection
    in the error.

    Raises:
        CompletionError: If the provider is neither ``anthropic`` nor an
            ``llm.providers`` entry, or the entry names an unregistered adapter.
    """
    from particles.config import get_config

    adapters = _get_adapters()
    if selection.provider == "anthropic":
        return adapters["anthropic"]("anthropic", selection.model)
    entry = get_config().llm.providers.get(selection.provider)
    if entry is None:
        # Config-load validation prevents this for file-loaded config; a
        # programmatically-mutated config or a caller's own selection can miss.
        raise CompletionError(
            f"{context} routes to unknown provider "
            f"{selection.provider!r} (not 'anthropic', not in llm.providers)"
        )
    factory = adapters.get(entry.adapter)
    if factory is None:
        raise CompletionError(
            f"llm.providers.{selection.provider} names unregistered adapter "
            f"kind {entry.adapter!r}; known kinds: {sorted(adapters)}"
        )
    return factory(selection.provider, selection.model)


async def complete(
    purpose: LLMPurpose,
    prompt: str,
    *,
    max_tokens: int,
    system: str | None = None,
    temperature: float | None = None,
    images: Sequence[VisionImage] | None = None,
    response_schema: dict[str, Any] | None = None,
    cache_prefix: str | None = None,
    **opts: object,
) -> str:
    """Resolve the provider for ``purpose`` and run one completion.

    The one-liner every call site uses. Pass ``images`` for a multimodal call,
    ``response_schema`` when the reply will be parsed as JSON,
    and ``cache_prefix`` to mark a prompt-cache boundary on the
    system turn. See :class:`CompletionProvider` for the failure
    contract.

    Call :func:`complete_with_provider_model` instead when the caller needs to
    record *which* pairing served the request.
    """
    text, _ = await complete_with_provider_model(
        purpose,
        prompt,
        max_tokens=max_tokens,
        system=system,
        temperature=temperature,
        images=images,
        response_schema=response_schema,
        cache_prefix=cache_prefix,
        **opts,
    )
    return text


async def complete_with_provider_model(
    purpose: LLMPurpose,
    prompt: str,
    *,
    max_tokens: int,
    system: str | None = None,
    temperature: float | None = None,
    images: Sequence[VisionImage] | None = None,
    response_schema: dict[str, Any] | None = None,
    cache_prefix: str | None = None,
    **opts: object,
) -> tuple[str, str]:
    """Run one completion and report the ``"<provider>:<model>"`` that served it.

    Identical to :func:`complete` but returns ``(text, provider_model)``. The
    provider is resolved **once** and both values come off that one object, so
    the reported pairing is necessarily the one that ran — :func:`get_provider`
    reads live config on every call (a reload mid-pass changes the answer), so
    resolving a second time to ask "who served that?" could disagree with the
    call it claims to describe.

    This is the seam the extraction path stamps particles from.
    The pairing is what was *requested*: no adapter reads the served model back
    off the response, so a vendor alias resolving to a dated snapshot is
    invisible here.
    """
    provider = get_provider(purpose)
    # The adapter reports the response's usage; this tags it with the purpose.
    with purpose_scope(purpose, temperature_requested=temperature is not None):
        text = await provider.complete(
            prompt,
            max_tokens=max_tokens,
            system=system,
            temperature=temperature,
            images=images,
            response_schema=response_schema,
            cache_prefix=cache_prefix,
            **opts,
        )
    return text, provider.provider_model


def would_batch(purpose: LLMPurpose, requests: int) -> bool:
    """Whether :func:`complete_many` would submit ``requests`` latency-tolerant calls as a batch.

    The same test :func:`complete_many_with_provider_model` applies: batching
    on, at least ``llm.batch.min_requests`` requests, a provider with a batch
    API, and, inside a consolidation run, batch-wait budget left.
    A caller that keeps per-item progress and breaker checks on its sequential
    path asks this first, so it takes the set path only when a batch would
    actually go. It does not resolve an egress refusal.
    """
    from particles.config import get_config

    batch_cfg = get_config().llm.batch
    if not batch_cfg.enabled or requests < batch_cfg.min_requests:
        return False
    if not isinstance(get_provider(purpose), BatchCompletionProvider):
        return False
    budget = current_batch_wait_budget()
    return budget is None or budget.can_submit()


async def complete_many(
    purpose: LLMPurpose,
    requests: Sequence[CompletionRequest],
    *,
    max_tokens: int,
    temperature: float | None = None,
    response_schema: dict[str, Any] | None = None,
    latency_tolerant: bool = False,
) -> list[str | None]:
    """Run many independent completions, batching them when that is allowed.

    The counterpart to :func:`complete` for a call site that has a *set* of
    unrelated prompts rather than one — a contradiction probe per candidate
    pair, a behavioural-match judgement per batch of beliefs. Results are
    positionally aligned with ``requests``; ``None`` marks a request that
    failed, mirroring the per-call degradation every such call site already
    implements.

    ``latency_tolerant`` is the caller's assertion that nobody is waiting for
    this — the nightly consolidation cycle sets it, an interactive
    ``particles lint`` does not. Only then, and only when the configured
    provider implements :class:`BatchCompletionProvider` and the request count
    clears ``llm.batch.min_requests``, is the work submitted as one batch (half
    price, minutes-to-hours). Every other path — flag unset, batching disabled,
    a provider without the capability, a job the provider refused — runs the
    same sequential ``complete()`` calls as before, so batching is a cost
    optimisation that can never change what a call site can compute.

    Call :func:`complete_many_with_provider_model` instead when the caller
    needs to record *which* pairing served the set.
    """
    results, _ = await complete_many_with_provider_model(
        purpose,
        requests,
        max_tokens=max_tokens,
        temperature=temperature,
        response_schema=response_schema,
        latency_tolerant=latency_tolerant,
    )
    return results


async def complete_many_with_provider_model(
    purpose: LLMPurpose,
    requests: Sequence[CompletionRequest],
    *,
    max_tokens: int,
    temperature: float | None = None,
    response_schema: dict[str, Any] | None = None,
    latency_tolerant: bool = False,
    failures_out: list[RequestFailure | None] | None = None,
) -> tuple[list[str | None], str]:
    """Run many independent completions and report the pairing that served them.

    Identical to :func:`complete_many` but returns
    ``(results, "<provider>:<model>")`` — the many-request twin of
    :func:`complete_with_provider_model`, and the seam the pooled
    extraction path stamps particles from. The provider is resolved **once**
    and both values come off that one object, for the same reason as the
    single-call variant: config can reload mid-pass, so re-resolving to ask
    "who served that?" could disagree with the calls it claims to describe.
    An empty request set returns ``([], "")`` without resolving a provider.

    ``failures_out``, when given, is extended with one entry per request,
    aligned with the results: ``None`` where text came back, otherwise the
    :class:`RequestFailure` that says whether a larger budget could help.
    """
    if not requests:
        return [], ""

    with purpose_scope(purpose, temperature_requested=temperature is not None):
        results, provider_model, failures = await _complete_many_scoped(
            get_provider(purpose),
            purpose,
            requests,
            max_tokens=max_tokens,
            temperature=temperature,
            response_schema=response_schema,
            latency_tolerant=latency_tolerant,
        )
    if failures_out is not None:
        failures_out.extend(failures)
    return results, provider_model


async def _complete_many_scoped(
    provider: CompletionProvider,
    purpose: LLMPurpose,
    requests: Sequence[CompletionRequest],
    *,
    max_tokens: int,
    temperature: float | None,
    response_schema: dict[str, Any] | None,
    latency_tolerant: bool,
) -> tuple[list[str | None], str, list[RequestFailure | None]]:
    """The body of :func:`complete_many_with_provider_model`, inside its purpose scope.

    Returns ``(results, provider_model, failures)``, all three aligned.
    """
    from particles.config import get_config

    batch_cfg = get_config().llm.batch
    batchable = (
        latency_tolerant
        and batch_cfg.enabled
        and len(requests) >= batch_cfg.min_requests
        and isinstance(provider, BatchCompletionProvider)
    )
    budget = current_batch_wait_budget()
    if batchable and budget is not None and not budget.can_submit():
        # The run's batch-wait budget is spent: serve this set the
        # way ``llm.batch.enabled: false`` would, and say so once per set.
        log.info(
            "Batch-wait budget spent (%.0fs of %.0fs); %d %s request(s) run "
            "sequentially at full price.",
            budget.spent_seconds,
            budget.budget_seconds,
            len(requests),
            purpose,
        )
        budget.record_sequential(len(requests))
        batchable = False
    if batchable and isinstance(provider, BatchCompletionProvider):
        reported: list[RequestFailure | None] = []
        try:
            results = await provider.complete_many(
                requests,
                max_tokens=max_tokens,
                temperature=temperature,
                response_schema=response_schema,
                failures_out=reported,
            )
        except Exception as exc:
            # The *job* could not be run (submission rejected, SDK too old to
            # expose batches, a transport failure). Fall through to sequential
            # rather than surfacing a cost optimisation as a capability loss —
            # an account-level failure raises again on the first sequential
            # call, where the breaker sees it as usual.
            log.warning(
                "Batch completion unavailable for purpose %s (%s); "
                "falling back to %d sequential call(s) at full price.",
                purpose,
                exc,
                len(requests),
            )
        else:
            # A provider that under-returns would silently misalign every
            # result with its request, so pad rather than trust the length.
            if len(results) != len(requests):
                log.error(
                    "Batch provider returned %d result(s) for %d request(s); "
                    "treating the remainder as unavailable.",
                    len(results),
                    len(requests),
                )
                results = [*results[: len(requests)]] + [None] * max(
                    0, len(requests) - len(results)
                )
            return results, provider.provider_model, _align_failures(results, reported)

    out, failures = await run_sequential(
        provider,
        requests,
        max_tokens=max_tokens,
        temperature=temperature,
        response_schema=response_schema,
    )
    return out, provider.provider_model, failures


async def run_sequential(
    provider: CompletionProvider,
    requests: Sequence[CompletionRequest],
    *,
    max_tokens: int,
    temperature: float | None,
    response_schema: dict[str, Any] | None,
) -> tuple[list[str | None], list[RequestFailure | None]]:
    """Serve ``requests`` one ``complete()`` call at a time, aligned results and failures.

    The sequential path every batching decision falls back to: the registry's
    own (batching off, below ``min_requests``, a refused job, a spent batch-wait
    budget) and a batch adapter's when that budget runs out between chunks.
    An
    account-level failure re-raises on the first call so the breaker
    trips once; any other failure is that one request's ``None``.
    """
    out: list[str | None] = []
    failures: list[RequestFailure | None] = []
    for request in requests:
        try:
            out.append(
                await provider.complete(
                    request.prompt,
                    max_tokens=max_tokens,
                    system=request.system,
                    temperature=temperature,
                    response_schema=response_schema,
                    cache_prefix=request.cache_prefix,
                )
            )
            failures.append(None)
        except Exception as exc:
            from particles.llm.errors import is_account_level_failure

            if is_account_level_failure(exc):
                # Every remaining call would fail the same way. Raise so the
                # caller's breaker trips once instead of the loop logging N
                # identical failures.
                raise
            log.info("Completion failed for one request of %d: %s", len(requests), exc)
            out.append(None)
            failures.append(
                RequestFailure.REFUSED
                if isinstance(exc, CompletionRefused)
                else RequestFailure.EMPTY
                if isinstance(exc, EmptyCompletionError)
                else RequestFailure.UNAVAILABLE
            )
    return out, failures


def _align_failures(
    results: Sequence[str | None], reported: Sequence[RequestFailure | None]
) -> list[RequestFailure | None]:
    """One failure kind per result, trusting an adapter's report only where it fits.

    Text is never a failure, and a ``None`` the adapter did not explain (it
    reports nothing, or reports short) reads as ``UNAVAILABLE``: the kind that
    retries nothing, so a silent adapter cannot buy a re-submission.
    """
    aligned: list[RequestFailure | None] = []
    for i, result in enumerate(results):
        if result is not None:
            aligned.append(None)
            continue
        kind = reported[i] if i < len(reported) else None
        aligned.append(kind if kind is not None else RequestFailure.UNAVAILABLE)
    return aligned
