# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The circuit-breaker seam every semantic LLM call goes through.

A thin wrapper around the ``semantic_lint`` completion purpose that
swallows API errors and returns the plain-text reply (or ``None`` on failure).
Consumers import ``_llm_call`` from here so the configured provider (and any
``set_client`` injection in tests) is honoured uniformly.

Relocated from ``operations/lint/_llm.py`` in 0.46.0 once the
``links_suggest`` operation became a second consumer, and from
``operations/_llm.py`` to the Client-layer ``llm`` package when extraction's
second reading of a contradiction became a consumer below ``operations``.
``particles.operations._llm`` is now an alias of this module, so the
census and extraction share one breaker and one failure count. The hardcoded model string
this module used to carry was removed; the model now resolves from
``config.llm.semantic_lint`` (falling back to ``config.llm.default``).

Circuit breaker
--------------------------
An *account-level* failure — bad / missing key (401), no permission (403), or an
out-of-credits billing error (a 400 "credit balance too low") — fails **every**
call, so the seam trips a process-wide breaker: subsequent calls short-circuit
to ``None`` without touching the API for ``config.llm.unavailable_backoff_seconds``
(then one half-open probe), and the condition is logged **once** rather than once
per call. A *per-call* failure (one bad prompt, a transient blip) does not trip —
it logs and returns ``None`` as before. The breaker is transparent: every
consumer still just sees ``None`` and degrades gracefully; a read surface can call
:func:`llm_circuit_open` to report that semantic analysis was skipped.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from particles.config import get_config, register_reset_hook
from particles.egress import EgressRefused
from particles.llm.errors import describe_account_level_failure, is_account_level_failure
from particles.llm.registry import EmptyCompletionError, RequestFailure

if TYPE_CHECKING:
    from collections.abc import Sequence

    from particles.llm import CompletionRequest, LLMPurpose

log = logging.getLogger(__name__)

# Process-wide circuit-breaker deadline (``time.monotonic`` seconds). While
# ``time.monotonic() < _tripped_until`` the seam short-circuits semantic LLM
# calls after an account-level failure.
_tripped_until: float = 0.0

# Process-wide count of failed semantic LLM calls (per-call failures AND
# account-level trips). Read surfaces diff this across an operation to
# disclose how many probes were skipped (honesty stance) — a
# refusal or transient failure otherwise silently under-counts findings
# without tripping the breaker or setting ``semantic_skipped``.
_failure_count: int = 0

# Process-wide count of breaker trips, and the cause class of the latest one.
# The breaker itself closes after ``llm.unavailable_backoff_seconds``, so a
# long operation cannot learn from :func:`llm_circuit_open` at its end whether
# the LLM went away mid-run; diffing the trip count around the run can.
_trip_count: int = 0
_last_trip_cause: str | None = None


def llm_trip_count() -> int:
    """Monotonic count of account-level breaker trips in this process.

    Diff it around an operation, exactly like :func:`llm_failure_count`, to learn
    whether the LLM became unavailable while it ran, even when the breaker has
    already half-opened again by the time the operation finishes.
    """
    return _trip_count


def llm_unavailable_cause() -> str | None:
    """The cause class of the latest breaker trip (``credit balance too low``), if any."""
    return _last_trip_cause


def llm_failure_count() -> int:
    """Monotonic count of failed semantic LLM calls in this process.

    Diff it around an operation (``before = llm_failure_count()`` … ``delta =
    llm_failure_count() - before``) rather than resetting, so concurrent
    readers cannot clobber each other. Reset (with the breaker) only via
    ``reset_config()``.
    """
    return _failure_count


def record_unusable_reply(what: str, reply: str) -> None:
    """Count a reply that arrived but carried no usable verdict as a failed call.

    A probe whose reply was cut at its token budget, or answered outside the
    protocol, skipped its pair exactly as a failed call does. Counting it here
    lets the read surfaces' "N probes failed" disclosure include it, rather
    than the pair reading as a clean "no".
    """
    global _failure_count
    _failure_count += 1
    log.warning(
        "%s reply carried no usable verdict; pair skipped (%d chars): %s",
        what,
        len(reply),
        _reply_excerpt(reply),
    )


#: How much of an unusable reply a warning shows from each end.
_EXCERPT_CHARS = 300


def _reply_excerpt(reply: str) -> str:
    """The reply, or its head and tail when long, for a warning.

    The tail is shown as well as the head because a malformed reply usually
    goes wrong at its end: a cut-off answer, a missing closing quote, or text
    after the JSON. The head alone hid that (2026-10-11).
    """
    if len(reply) <= 2 * _EXCERPT_CHARS:
        return repr(reply)
    return f"{reply[:_EXCERPT_CHARS]!r} … {reply[-_EXCERPT_CHARS:]!r}"


def _reset_llm_state() -> None:
    """Reset the breaker + failure counter (uniform test isolation)."""
    global _tripped_until, _failure_count, _trip_count, _last_trip_cause
    _tripped_until = 0.0
    _failure_count = 0
    _trip_count = 0
    _last_trip_cause = None


register_reset_hook(_reset_llm_state)


#: The output budget of a short probe: a verdict, a reason line, a small JSON
#: object. The answer itself is ~60 tokens, but a purpose routed to a model
#: that thinks by default (claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5)
#: spends its thinking from the same ``max_tokens``. On 2026-10-11 a
#: claude-haiku-5-5 contradiction probe spent the whole of a 250-token budget
#: thinking and returned no text block, so the re-anchor pass left a restatement
#: UNRESTATED although its probe and second reading had passed. The fix is room,
#: not a thinking-off request: claude-sonnet-5-5 rejects ``disabled``, and the
#: Opus 5.5 and Fable 5 models cannot turn thinking off at all. A ceiling
#: costs nothing unless it is used: a model that does not think writes the same
#: ~60 tokens it did at 250, and a reply cut here is still read as no verdict.
PROBE_MAX_TOKENS = 4096


#: The account-level predicate now lives in the Client-layer ``llm`` package
#: (``particles.llm.errors``) so the extraction seam — which cannot import
#: Engine code — can classify the same failures and abort a bulk run instead of
#: repeating a doomed call per snapshot. Re-exported under the historical
#: private name so this module's call site and its tests are unchanged.
_is_account_level = is_account_level_failure


def llm_circuit_open() -> bool:
    """True while the account-level circuit breaker is tripped.

    A read surface uses this to set ``semantic_skipped`` — telling the client
    semantic analysis was skipped because the LLM is unavailable, rather than
    silently returning fewer results.
    """
    return time.monotonic() < _tripped_until


def _trip(exc: BaseException) -> None:
    """Open the breaker on an account-level failure and log it once."""
    global _tripped_until, _trip_count, _last_trip_cause
    backoff = get_config().llm.unavailable_backoff_seconds
    _tripped_until = time.monotonic() + backoff
    _trip_count += 1
    _last_trip_cause = describe_account_level_failure(exc)
    log.error(
        "LLM unavailable (account-level: %s) — suppressing semantic LLM "
        "calls for %ss; fix the API key / credit balance to re-enable.",
        exc,
        backoff,
    )


async def _llm_call(
    prompt: str,
    max_tokens: int = PROBE_MAX_TOKENS,
    system: str | None = None,
    response_schema: dict[str, Any] | None = None,
    purpose: LLMPurpose = "semantic_lint",
    temperature: float | None = None,
    *,
    empty_reply_as_text: bool = False,
) -> str | None:
    # ``empty_reply_as_text`` is for a call site that re-issues a budget
    # failure at a larger budget: a reply that came back HTTP 200 with no text
    # (an adaptive-thinking model that spent the whole budget before answering)
    # returns ``""`` instead of ``None``, uncounted, so the call site sees it
    # as the cut reply it is and counts only the outcome it settles on.
    #
    # Budgets: on a model that thinks by default (Haiku 5.5, Sonnet 5 and 5.5,
    # Opus 5 and later, Fable 5) thinking spend counts against ``max_tokens``
    # and can consume the whole budget before any text block. A probe call
    # site passes :data:`PROBE_MAX_TOKENS` (the default here), never a budget
    # sized to the answer alone.
    global _tripped_until, _failure_count
    if time.monotonic() < _tripped_until:
        # Breaker open: an account-level failure is in effect. Do not hammer a
        # dead API — the trip was already logged once.
        return None
    try:
        from particles.llm import complete

        # ``system`` carries trusted instructions when the caller fences
        # untrusted content into ``prompt`` (F3 hardening); it defaults to None
        # so existing call sites are unchanged. ``response_schema`` (
        # §5) rides through for the JSON-shaped probes; None for text protocols.
        # ``purpose`` selects the per-purpose provider routing;
        # the abstraction pass passes "abstraction", every prior call
        # site keeps the default. The circuit breaker is deliberately shared
        # across purposes — an account-level failure fails them all.
        # ``temperature`` is None (the provider default) unless a caller needs a
        # repeatable verdict; a model that rejects the parameter is retried
        # without it by the adapter.
        result = await complete(
            purpose,
            prompt,
            max_tokens=max_tokens,
            system=system,
            response_schema=response_schema,
            temperature=temperature,
        )
        _tripped_until = 0.0  # success (incl. the half-open probe) clears the breaker
        return result
    except EgressRefused as exc:
        # A policy, not a failure: never counted, never trips the
        # breaker, never logged as an error. The caller degrades as for None.
        log.debug("LLM call not made: %s", exc)
        return None
    except Exception as exc:
        if empty_reply_as_text and isinstance(exc, EmptyCompletionError):
            _tripped_until = 0.0  # the model answered: the account is fine
            return ""
        _failure_count += 1
        if _is_account_level(exc):
            _trip(exc)
        else:
            log.error("LLM call failed: %s", exc)
        return None


async def _llm_call_many(
    requests: Sequence[CompletionRequest],
    max_tokens: int = PROBE_MAX_TOKENS,
    response_schema: dict[str, Any] | None = None,
    purpose: LLMPurpose = "semantic_lint",
    *,
    latency_tolerant: bool = False,
    temperature: float | None = None,
    failures_out: list[RequestFailure | None] | None = None,
) -> list[str | None]:
    """The :func:`_llm_call` contract for a *set* of independent prompts.

    Same breaker, same failure counting, same "``None`` means degrade" promise —
    but the whole set goes to :func:`particles.llm.complete_many`, which submits
    it as one half-price batch when ``latency_tolerant`` is set and the
    configured provider supports batching. Results are positionally aligned with
    ``requests``.

    ``latency_tolerant`` is the caller's assertion that no human is waiting:
    the nightly consolidation cycle sets it; ``particles lint`` and the
    interactive audit do not, and get the sequential path unchanged.

    An open breaker short-circuits the whole set without touching the API, and
    an account-level failure raised mid-set trips the breaker once — the
    per-set analogue of not hammering a dead API once per probe.

    ``failures_out``, when given, is extended with one entry per request:
    ``None`` where text came back, else the :class:`RequestFailure` that says
    whether a larger budget could help (``EMPTY``), so a caller retries what
    :func:`_llm_call`'s ``empty_reply_as_text`` would retry and nothing else.
    A set that never ran reads as ``UNAVAILABLE``.
    """
    global _tripped_until, _failure_count
    if not requests:
        return []

    def none_ran() -> list[str | None]:
        if failures_out is not None:
            failures_out.extend([RequestFailure.UNAVAILABLE] * len(requests))
        return [None] * len(requests)

    if time.monotonic() < _tripped_until:
        return none_ran()
    reported: list[RequestFailure | None] = []
    try:
        if failures_out is None:
            from particles.llm import complete_many

            results = await complete_many(
                purpose,
                requests,
                max_tokens=max_tokens,
                temperature=temperature,
                response_schema=response_schema,
                latency_tolerant=latency_tolerant,
            )
        else:
            from particles.llm import complete_many_with_provider_model

            results, _ = await complete_many_with_provider_model(
                purpose,
                requests,
                max_tokens=max_tokens,
                temperature=temperature,
                response_schema=response_schema,
                latency_tolerant=latency_tolerant,
                failures_out=reported,
            )
    except EgressRefused as exc:
        log.debug("Batched LLM call not made: %s", exc)
        return none_ran()
    except Exception as exc:
        _failure_count += len(requests)
        if _is_account_level(exc):
            _trip(exc)
        else:
            log.error("Batched LLM call failed for %d request(s): %s", len(requests), exc)
        return none_ran()
    if failures_out is not None:
        # An adapter that cannot say why a request failed reports nothing: its
        # every ``None`` reads as UNAVAILABLE, the reading that retries nothing.
        if len(reported) == len(results):
            failures_out.extend(reported)
        else:
            failures_out.extend(
                None if r is not None else RequestFailure.UNAVAILABLE for r in results
            )
    # The job ran. Individual dead requests still count toward the disclosure
    # counter so a read surface can report how many probes went unanswered.
    failed = sum(1 for r in results if r is None)
    _failure_count += failed
    if failed < len(results):
        _tripped_until = 0.0  # at least one success clears the breaker
    return results
