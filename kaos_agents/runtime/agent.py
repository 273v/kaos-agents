"""BaseAgent — the core agent loop.

Stateless agent that orchestrates memory, tool calling, and LLM dispatch.
The agent is reconstructed per MCP call from session_id. All persistent
state lives in SessionMemory, which hydrates from VFS.

Two execution modes:
- ``run()`` — streaming: yields ``KaosEvent`` objects progressively
- ``turn()`` — blocking: collects all events, returns ``AgentResponse``

The 8-step turn (both modes share the same logic):
1. Hydrate memory from store (or create fresh)
2. Begin turn (clear ephemeral sections)
3. Add user message to MESSAGES section
4. Assemble context from memory
5. Classify intent
6. Dispatch to handler (respond, tool_use, research, plan, clarify)
7. Update memory (response, actions, findings)
8. End turn, persist, return response
"""

from __future__ import annotations

import contextlib
import contextvars
import re
import time
import uuid
from collections.abc import AsyncIterator, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from kaos_core.logging import get_logger
from kaos_llm_core import InputField, OutputField, Signature

from kaos_agents._constants import FALLBACK_RECENT_MESSAGES
from kaos_agents.base.agent import KaosAgent
from kaos_agents.context.classify import classify_intent
from kaos_agents.events import (
    CitationFound,
    EventEmitter,
    IntentClassified,
    KaosEvent,
    MemoryEvent,
    MemoryEventKind,
    PatternMismatch,
    RunError,
    Span,
    SpanPhase,
    SpanSubject,
    TextDelta,
    TurnSummary,
    UsageObserved,
    collect_events,
    emit_memory_added,
    emit_usage_observed,
    use_emitter,
)
from kaos_agents.memory.session import SessionMemory
from kaos_agents.memory.store import SessionStore
from kaos_agents.settings import KaosAgentSettings
from kaos_agents.types import (
    ZERO_USAGE,
    IntentResult,
    IntentType,
    InvocationUsage,
    ToolExecution,
)
from kaos_agents.types.memory import MemoryType

# Default instruction for the respond handler. Module-level constant
# so it's auditable and overridable (subclasses can replace self._respond_instruction).
_DEFAULT_RESPOND_INSTRUCTION = "You are a helpful assistant."

# Defense-in-depth: scratchpad-tag closers that instruction-tuned
# models (Claude 4.x family, GPT-5.x) hallucinate when given an
# opener-only field marker. ChatCodec / XMLCodec are no longer used
# in the respond path, but a closer that bleeds into a JSON string
# value (or arrives via a future non-JSON codec) is still stripped
# here so the SSE wire stays clean. The patterns are conservative:
# only whole bracketed `[/name]` / `</name>` lines that look like
# field-name slugs (no internal whitespace).
_STRIP_SCRATCHPAD_RE = re.compile(
    r"^[ \t]*(?:\[/\w+\]|</\w+>)[ \t]*\n?",
    re.MULTILINE,
)


class RespondSignature(Signature):
    """Generate a conversational response to the user's message.

    The agent's voice + tone is governed by the ``instructions=`` kwarg
    passed to the :class:`Call` (defaults to "You are a helpful
    assistant."). Subclasses or callers override the instructions to
    project a different persona without changing the I/O contract here.

    Answer directly and concisely from what you know and from
    ``conversation_history``; do not hedge, stall, or ask for
    clarification when the message can reasonably be answered. For a
    short acknowledgement ("thanks!") reply briefly without manufacturing
    new content.

    Grounding discipline for self-referential turns: when the user reacts
    to or asks about your own earlier reply ("do you hear what you just
    said?", "find the flaw in your last response", "what did you mean?",
    "you're wrong"), answer ONLY from the actual ``conversation_history``
    — quote or paraphrase what you genuinely said there. The illustrative
    examples in this prompt are NOT part of this conversation; never
    describe their topics as something you discussed. Never claim you
    said, did, or introduced something that is not present in
    ``conversation_history``.

    If the user's reaction is vague and you cannot point to a specific
    problem in your actual prior reply, do NOT invent or apologize for a
    fault. Instead, briefly restate what you actually said (per the
    history) and ask what specifically they would like you to revisit.
    A grounded "here is what I said — what concerns you?" is always
    better than a confident self-criticism you cannot support from the
    transcript.
    """

    message: str = InputField(description="The user's message.")
    conversation_history: str = InputField(description="Recent conversation history for context.")
    response: str = OutputField(description="Your response to the user.")


if TYPE_CHECKING:
    from kaos_core.vfs.core import VirtualFileSystem

    from kaos_agents.types.providers import ProviderConfig

logger = get_logger(__name__)


def _generate_run_id() -> str:
    """Generate a unique run ID for event correlation."""
    return f"run_{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True, slots=True)
class _FullScanDecision:
    """Result of the lexical-narrowing-vs-full-scan decision (I3)."""

    full_scan: bool
    reason: str
    est_full_scan_usd: float
    n_filter_chunks: int


def _decide_full_scan(
    *,
    n_docs: int,
    n_sentences: int,
    chunk_size: int,
    budget_usd: float,
    cost_per_call_usd: float,
    plan_floor: int,
) -> _FullScanDecision:
    """Decide whether to scan the full corpus or lexically narrow first.

    0.1.27 (I3). Lexical narrowing (ngram / token / BM25) trades recall
    for cost in front of a vocabulary-robust semantic filter, so the
    decision is made against the thing it trades against — the cost
    budget — not a proxy like document or sentence count (which ignore
    the model's per-call cost and the session budget). Full-scan when a
    full pass fits the budget (or the corpus is below the doc floor);
    narrow only when a full scan would blow it. Pure function — the
    policy scales with corpus size, model unit-cost, and budget, and is
    unit-testable in isolation.

    ``chunk_size`` is the filter batch size (sentences per LLM call) so
    ``n_filter_chunks`` — the real cost driver — is ``ceil(n/chunk)``.
    """
    n_filter_chunks = (n_sentences + chunk_size - 1) // chunk_size if n_sentences > 0 else 0
    est = n_filter_chunks * cost_per_call_usd
    if n_docs < plan_floor:
        return _FullScanDecision(
            True, f"full-scan: {n_docs} docs < floor={plan_floor}", est, n_filter_chunks
        )
    if n_sentences > 0 and est <= budget_usd:
        return _FullScanDecision(
            True,
            f"full-scan: est ${est:.3f} <= budget ${budget_usd:.2f} "
            f"({n_sentences} sentences / {chunk_size}-chunk) — the semantic "
            "filter scans the full corpus; lexical narrowing would only risk recall",
            est,
            n_filter_chunks,
        )
    return _FullScanDecision(
        False,
        f"narrow: est ${est:.3f} > budget ${budget_usd:.2f} ({n_sentences} sentences)",
        est,
        n_filter_chunks,
    )


def _findings_recall_miss(result: Any) -> bool:
    """True when a FindingsAgent run refused for a *recall* reason.

    0.1.27 (I3). Distinguishes "the search didn't surface the answer"
    (``refusal`` set, no budget stop) from "the agent ran out of budget"
    (``budget_exceeded``). Only the former warrants widening a speculative
    lexical narrowing to the recall floor (``strategy=NONE``): the answer
    may exist but the BM25/ngram step dropped it before the semantic
    filter could judge it. A budget stop, by contrast, means the agent
    did not finish looking — re-running on a larger view would just burn
    more budget, so it is left to the caller's budget remediation.
    """
    return result.refusal is not None and not result.budget_exceeded


def _bare_name(name: Any) -> str:
    """Human-readable basename: strip any path + percent-decode."""
    if not name:
        return ""
    short = str(name).rsplit("/", 1)[-1]
    try:
        from urllib.parse import unquote

        short = unquote(short)
    except Exception:
        pass
    return short


def _source_uri_for_item(item: Any, filename: str, parsed: Any | None) -> str:
    """Pick the originating-document identifier the USER knows it by.

    0.1.27 (I3 attribution). Provenance has to resolve to the name shown
    in the documents panel and used in the user's query ("MNDA - Acme") —
    not a parser artifact. SPA uploads are parsed from temp files, so
    ``ContentDocument.metadata.source.uri`` is a throwaway path like
    ``/tmp/tmp52cu95ct.docx``; and near-identical templates share a
    generic ``metadata.title`` ("Mutual Non-Disclosure Agreement") that
    can't tell one file from another. Both leave the synthesis LLM unable
    to attribute a clause to the file the user named (NDA-matrix
    attribution miss, 2026-05-30). So the DOCUMENTS-item filename — the
    user-facing identity — wins; parsed title / source-uri are fallbacks
    only when the item carries no usable name.

    ``item`` is currently unused but kept in the signature so callers can
    pass per-item context if a future picker needs it.
    """
    item_name = _bare_name(filename)
    if item_name and item_name != "(unnamed)":
        return item_name
    if parsed is not None:
        pmeta = getattr(parsed, "metadata", None)
        ptitle = getattr(pmeta, "title", None) if pmeta is not None else None
        if ptitle:
            return str(ptitle)
        psrc = getattr(pmeta, "source", None) if pmeta is not None else None
        puri = getattr(psrc, "uri", None) if psrc is not None else None
        if puri:
            return _bare_name(puri) or filename
    return filename or "(unnamed)"


def _build_citation_uri(
    *,
    source_uri: str | None,
    block_ref: str,
    finding_id: str,
) -> str:
    """Build the ``CitationFound.source_uri`` string for a finding.

    Pure helper extracted so the IRI-safety contract is unit-testable
    without standing up a FindingsAgent run.

    Format precedence:

    * ``source_uri`` + ``block_ref`` -> ``"{source_uri}{block_ref}"``
      (composite filename + JSON-pointer fragment). ``block_ref`` is
      ALREADY a JSON-pointer string that starts with ``#`` (e.g.
      ``"#/body/3"``), so the composite is simply concatenated — NOT
      ``f"{source_uri}#{block_ref}"``. A naive ``#``-joined form
      produces ``"filename##/body/3"`` (double-hash), which the
      kaos-graph Turtle exporter rejects with
      ``ValueError: Invalid IRI code point '#'`` because IRIs may
      carry at most one fragment-identifier ``#`` (RFC 3987 §2.2 /
      RFC 3986 §3). That was the corpus-stress regression introduced
      by the first version of the citation source_uri JOIN —
      ``tests/unit/test_citation_uri_format.py`` pins the contract.
    * ``source_uri`` without a ``block_ref`` -> ``source_uri`` alone.
    * No ``source_uri`` -> ``block_ref`` if present (legacy path),
      else ``finding_id`` (last-resort opaque hex anchor).

    The single-hash composite is also what the SPA Citations panel
    parses (``split('#', 1)`` for label/back-link).
    """
    if source_uri:
        return f"{source_uri}{block_ref}" if block_ref else source_uri
    return block_ref or finding_id


class BaseAgent(KaosAgent):
    """Core agent with the 8-step turn loop.

    Canonical concrete implementation of :class:`KaosAgent`. Subclasses
    (ChatAgent, PlanExecuteAgent, ResearchAgent) override dispatch
    handlers for each intent type; BaseAgent provides the loop
    scaffolding shared by every pattern.

    Two execution modes:
    - ``run(message, session_id)`` yields ``KaosEvent`` progressively
    - ``turn(message, session_id)`` returns ``AgentResponse`` (default
      from :class:`KaosAgent` — collects events from ``run()`` and
      converts via :func:`events_to_response`)

    The agent is stateless — constructed per call, not per session.
    All state lives in SessionMemory.
    """

    def __init__(
        self,
        vfs: VirtualFileSystem,
        *,
        model: str | None = None,
        settings: KaosAgentSettings | None = None,
        provider: ProviderConfig | None = None,
        instructions: str | None = None,
    ) -> None:
        self._settings = KaosAgentSettings.resolve(settings)
        self._store = SessionStore(vfs)
        self._model = model or self._settings.default_llm_model
        self._provider = provider
        # WS-0.4: ``Agent.instructions`` is threaded from the top-level
        # ``Agent`` config through Runner → pattern classes → BaseAgent.
        # Prior to WS-0.4 this field was advertised as "core identity" on
        # the ``Agent`` public API (config.py:57) but never reached the
        # internal agents — every pattern used a hardcoded default. Now:
        #
        # - ``_simple_respond`` uses self._instructions when set.
        # - ``ChatAgent._handle_tool_use_streaming`` composes its ReAct
        #   instruction with the caller's instructions.
        # - Pattern-specific defaults (``_DEFAULT_RESPOND_INSTRUCTION``,
        #   ``_REACT_INSTRUCTION``) apply only when
        #   ``instructions is None``.
        self._instructions: str | None = instructions

    # ContextVar for per-call instruction overrides — replaces the legacy
    # ``self._instructions = augmented; try: ...; finally: self._instructions = saved``
    # mutation pattern. ContextVar propagates correctly across awaits and
    # is task-local, so concurrent invocations of the same agent instance
    # never see each other's overrides. Read via :attr:`instructions`.
    _INSTRUCTIONS_OVERRIDE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
        "kaos_agents._instructions_override", default=None
    )

    @property
    def instructions(self) -> str | None:
        """Resolved instructions: per-call override (if set) or the agent default.

        Subclass dispatch paths (e.g. ResearchAgent's ReAct escalation) push a
        temporary augmented prompt via :meth:`override_instructions` instead of
        mutating ``self._instructions`` directly.
        """
        return self._INSTRUCTIONS_OVERRIDE.get() or self._instructions

    @classmethod
    @contextlib.contextmanager
    def override_instructions(cls, augmented: str | None) -> Generator[None]:
        """Push a per-call instructions override for the lifetime of the block.

        ContextVar-backed so the override is task-local and propagates across
        awaits — safe for concurrent invocations of the same agent instance.
        """
        token = cls._INSTRUCTIONS_OVERRIDE.set(augmented)
        try:
            yield
        finally:
            cls._INSTRUCTIONS_OVERRIDE.reset(token)

    def _model_for_role(self, role: str) -> str:
        """Resolve the model to use for a specific role.

        If a ProviderConfig is attached, delegates to its role_models map.
        Otherwise returns the agent's default model.

        Special cases:
        - role='plan' falls back to settings.planning_llm_model when no
          provider is set (backward compat with the pre-provider path).
        """
        if self._provider is not None:
            from kaos_agents.types.providers import ModelRole

            try:
                return self._provider.model_for(ModelRole(role))
            except ValueError:
                return self._provider.default
        # Backward compat: planning has its own settings field
        if role == "plan":
            return self._settings.planning_llm_model
        # Research pattern gets a sonnet-grade default — retrieval-query
        # quality scales with model strength (observed BM25 top_score
        # 6.4 → 16.9 between haiku-4-5 and sonnet-4-6 / gpt-5.4-mini on
        # identical legal-corpus queries) and aggregate synthesis is
        # materially more reliable.
        if role == "research":
            return self._settings.research_llm_model
        return self._model

    async def run(
        self,
        message: str,
        session_id: str,
        *,
        is_internal_iteration: bool = False,
    ) -> AsyncIterator[KaosEvent]:
        """Execute a single agent turn, yielding events progressively.

        This is the primary streaming entry point. Yields ``KaosEvent``
        objects at each step of the 8-step loop. Consumers iterate:

            async for event in agent.run("Find EPA actions", "session-1"):
                match event:
                    case Span(subject=SpanSubject.TURN, phase=SpanPhase.START): ...
                    case Span(subject=SpanSubject.TOOL_CALL, phase=SpanPhase.START): ...
                    case TurnSummary(): ...

        Args:
            message: The user's message.
            session_id: Session identifier for memory persistence.
            is_internal_iteration: When True, the caller is replaying the
                SAME user message under an outer multi-iteration loop
                (e.g. kaos-agents' AgenticLoop critic-driven replan). The
                agent will NOT persist the user message to
                ``SessionMemory.MESSAGES`` (it's already there from
                iteration 1) and will NOT persist the intermediate
                assistant response. The caller is expected to call
                ``POST /v1/sessions/{id}/memory/messages/turn`` once after
                the loop terminates so memory has exactly one user entry
                plus one assistant entry per turn. Default False keeps
                single-turn callers (CLI, MCP tool, single-shot API
                clients) unchanged. See the iteration-leak fix in
                ``docs/plans/2026-05-19-agentic-loop-honesty.md`` §3.1.a.

        Yields:
            KaosEvent subclass instances in execution order.
        """
        run_id = _generate_run_id()
        emitter = EventEmitter(session_id=session_id, run_id=run_id)

        # Open an event collector so span auto-stitching works:
        # - Each span_start pushes its span_id onto the collector's stack.
        # - The next span_start (e.g. TOOL_CALL inside a TURN) reads the
        #   stack top to synthesize parent_span_id automatically.
        # - span_complete pops.
        # Without this, every span_start lands as a root (parent_span_id
        # null) and OTel tracing flattens the turn → step → tool_call
        # tree. The collector's events list is not consumed — events
        # still flow out via `yield`. This block must wrap every span
        # emission, including those inside dispatched patterns
        # (chat / plan_execute / research) which receive the same
        # emitter and run inside this generator's frame.
        # Theme A (2026-05-25): also publish ``emitter`` to the
        # ``_active_emitter_var`` ContextVar via ``use_emitter`` so deep
        # helpers (capabilities.retrieve._invoke_tool, actions.tool_bridge
        # asyncio.timeout handler, planning.act._act_tool asyncio.timeout
        # handler) can call ``active_emitter().emit(RunError, ...)`` /
        # ``span_error(SpanSubject.TOOL_CALL, ...)`` without the emitter
        # being threaded through their signatures. The collector scope
        # is what captures the events; the emitter scope is what lets
        # those helpers produce events with full base-field metadata.
        with collect_events(), use_emitter(emitter):
            async for event in self._run_inner(
                message,
                session_id,
                emitter,
                run_id,
                is_internal_iteration=is_internal_iteration,
            ):
                yield event

    async def _run_inner(
        self,
        message: str,
        session_id: str,
        emitter: EventEmitter,
        run_id: str,
        *,
        is_internal_iteration: bool = False,
    ) -> AsyncIterator[KaosEvent]:
        """Body of run() — extracted so the outer generator can wrap it
        in a `with collect_events()` block for span-tree stitching."""
        # Step 1: Hydrate memory
        memory = await self._store.load_or_create(session_id)
        logger.debug(
            "agent.step1_hydrate: session=%s total_tokens=%d turn_history=%d",
            session_id,
            memory.total_tokens,
            memory.turn_count,
        )

        # Step 2: Begin turn
        memory.begin_turn()
        turn_number = memory.turn_count + 1
        logger.debug("agent.step2_begin_turn: session=%s turn_number=%d", session_id, turn_number)

        turn_name = f"turn.{turn_number}"
        turn_t0 = time.monotonic()
        turn_span = emitter.span_start(
            SpanSubject.TURN,
            name=turn_name,
            attributes={"turn_number": turn_number},
        )
        turn_span_id = turn_span.span_id
        yield turn_span

        # Step 3: Add user message.
        # Skipped when this run is an internal critic-driven replay of
        # the same user turn (AgenticLoop iteration 2+). The canonical
        # write is performed once at loop exit via POST
        # /v1/sessions/{id}/memory/messages/turn. See the iteration-leak
        # fix in docs/plans/2026-05-19-agentic-loop-honesty.md §3.1.a.
        if not is_internal_iteration:
            memory.add(MemoryType.MESSAGES, f"user: {message}")
            emit_memory_added(MemoryType.MESSAGES.value, item_count=1)
        logger.debug(
            "agent.step3_add_message: session=%s message_len=%d internal=%s",
            session_id,
            len(message),
            is_internal_iteration,
        )

        # WU-G.2 / #352 — set the sticky corpus flag whenever the
        # DOCUMENTS section is non-empty entering this turn. The flag
        # persists with the SessionMemory snapshot so a follow-up turn
        # whose total-budget trim drops every DOCUMENTS body still
        # sees a "corpus reachable via search_memory" handle. Calling
        # this here (BEFORE assemble_context) is what lets
        # ``assemble_context``'s default ``pin_corpus_handles=None``
        # see the flag.
        if (
            memory.has_section(MemoryType.DOCUMENTS)
            and memory.section_item_count(MemoryType.DOCUMENTS) > 0
        ):
            memory.mark_corpus_attached()

        # Step 4: Assemble context (query-aware when sections are large)
        from kaos_agents.context.assemble import assemble_context

        context_items = assemble_context(
            memory,
            message,
            sections=[
                MemoryType.MESSAGES,
                MemoryType.ACTIONS,
                MemoryType.FINDINGS,
                MemoryType.DOCUMENTS,
            ],
            total_budget_tokens=self._settings.default_context_budget_tokens,
            priority_order=[
                MemoryType.MESSAGES,
                MemoryType.FINDINGS,
                MemoryType.DOCUMENTS,
                MemoryType.ACTIONS,
            ],
            retrieval_threshold=self._settings.retrieval_threshold,
        )

        context_section_counts = {
            mt.value: len(items) for mt, items in context_items.items() if items
        }
        context_total_items = sum(context_section_counts.values())
        logger.debug(
            "agent.step4_assemble: session=%s sections=%s total_items=%d",
            session_id,
            context_section_counts,
            context_total_items,
        )

        # Step 5: Classify intent. Auth / rate-limit / service-unavailable /
        # transport / context-too-large failures from the classifier must
        # NOT silently drop through to the heuristic fallback or to an
        # empty dispatch — they need to surface as a structured RunError
        # so downstream tool wrappers can convert to ToolResult.create_error.
        # See ``classify_intent`` in ``kaos_agents/context/classify.py`` for
        # the "which exceptions re-raise" contract and probe 4b in
        # ``docs/design/skeptic-prod-ops-findings.md`` for the why.
        try:
            intent = await self._classify(message, memory, context_items)
        except Exception as exc:
            from kaos_agents.errors import classify_agent_failure

            failure = classify_agent_failure(exc)
            error_type = failure.kind if failure is not None else type(exc).__name__
            recovery_hint = (
                failure.recovery_hint
                if failure is not None
                else "Check logs for details. Try a simpler query."
            )
            logger.warning(
                "agent.run: intent classification failed (%s): %s; "
                "emitting RunError(error_type=%s)",
                type(exc).__name__,
                exc,
                error_type,
            )
            yield emitter.emit(
                RunError,
                error_type=error_type,
                message=str(exc),
                recovery_hint=recovery_hint,
            )
            # End the turn span before returning — otherwise the span
            # collector ends with a dangling parent and downstream OTel
            # traces show an unterminated turn.
            turn_duration_ms = (time.monotonic() - turn_t0) * 1000.0
            yield emitter.span_complete(
                SpanSubject.TURN,
                span_id=turn_span_id,
                name=turn_name,
                duration_ms=turn_duration_ms,
                attributes={"turn_number": turn_number, "error": error_type},
            )
            # Emit a TurnSummary so consumers that pattern-match on
            # ``TurnSummary`` (Runner.turn(), CLI, MCP tool wrapper) still
            # see a terminal frame instead of an unbounded stream.
            yield emitter.emit(
                TurnSummary,
                text="",
                intent="",
                tool_calls=(),
                tokens_used=0,
                cost_usd=0.0,
                input_tokens=0,
                output_tokens=0,
            )
            return

        yield emitter.emit(
            IntentClassified,
            intent=intent.intent.value,
            confidence=intent.confidence,
            reasoning=intent.reasoning,
        )

        logger.debug(
            "agent.run: session=%s intent=%s confidence=%.2f",
            session_id,
            intent.intent.value,
            intent.confidence,
        )

        # Step 6: Dispatch to streaming handler — yields events from the handler.
        #
        # Track-3 chunk A2 collapsed the parallel ``tool_calls`` /
        # ``tool_call_summaries`` lists into a single ``tool_executions``
        # list of :class:`ToolExecution` value records. The wire-side
        # :class:`ToolCallSummary` is derived via ``ToolExecution.to_summary()``
        # at TurnSummary emission time, with per-tool cost attribution
        # backfilled via dataclass replace.
        response_text = ""
        tool_executions: list[ToolExecution] = []
        # Per-tool LLM usage attribution (P8 / N2). Keyed by tool_name —
        # ``UsageObserved.source`` is informational and the convention is
        # for tool implementations to set ``source`` to the tool name (or
        # a stable prefix matching the tool name) when the tool itself
        # drove an LLM call. Tools that don't call an LLM never emit a
        # UsageObserved and stay at zero attribution. Multiple calls to
        # the same tool sum into the same bucket.
        per_tool_usage: dict[str, InvocationUsage] = {}

        logger.debug(
            "agent.step6_dispatch: session=%s intent=%s pattern=%s",
            session_id,
            intent.intent.value,
            type(self).__name__,
        )

        turn_usage = ZERO_USAGE
        try:
            async for event in self._dispatch_streaming(
                intent, message, memory, context_items, emitter
            ):
                # Track 3 chunk B2 — emit RDF triples for the events the
                # session knowledge graph cares about (tool calls, steps,
                # citations). emit_from_event is a no-op for events outside
                # the v1 vocabulary and never raises.
                from kaos_agents.memory.triples import emit_from_event

                emit_from_event(event, memory)
                yield event
                # Collect response data from terminal events for memory update
                if isinstance(event, TextDelta):
                    response_text += event.content
                elif isinstance(event, Span) and event.subject == SpanSubject.TOOL_CALL:
                    if event.phase == SpanPhase.COMPLETE:
                        attrs = event.attributes
                        tool_executions.append(
                            ToolExecution.from_dict_args(
                                tool_name=str(attrs.get("tool_name", "")),
                                arguments={},  # Args live on the START span; not threaded here
                                call_id=str(attrs.get("call_id", "")),
                                result_summary=str(attrs.get("result_summary", "")),
                                is_error=bool(attrs.get("is_error", False)),
                                duration_ms=event.duration_ms or 0.0,
                                plan_id=str(attrs.get("plan_id") or "") or None,
                                step_id=str(attrs.get("step_id") or "") or None,
                            )
                        )
                elif isinstance(event, UsageObserved):
                    turn_usage = turn_usage + InvocationUsage.from_llm_usage(event)
                    # Attribute to a tool when the source matches a tool
                    # name we've seen this turn (or starts with one — for
                    # sub-call sources like "rag-query.verifier"). Match
                    # is best-effort; unattributed usage stays in turn
                    # totals only.
                    src = (event.source or "").strip()
                    if src:
                        usage = InvocationUsage.from_llm_usage(event)
                        per_tool_usage[src] = per_tool_usage.get(src, ZERO_USAGE) + usage
        except Exception as exc:
            from kaos_agents.errors import classify_agent_failure

            failure = classify_agent_failure(exc)
            error_type = failure.kind if failure is not None else type(exc).__name__
            recovery_hint = (
                failure.recovery_hint
                if failure is not None
                else "Check logs for details. Try a simpler query."
            )
            logger.warning(
                "agent.run: dispatch failed (%s, error_type=%s): %s",
                type(exc).__name__,
                error_type,
                exc,
            )
            yield emitter.emit(
                RunError,
                error_type=error_type,
                message=str(exc),
                recovery_hint=recovery_hint,
            )

        # If no TextDelta events were yielded, get response from the non-streaming path.
        # This handles the case where _dispatch_streaming falls back to _dispatch.
        if not response_text:
            # The streaming handler may have set response_text via a different mechanism.
            # For BaseAgent's simple respond, we use the non-streaming path.
            pass

        # Auto-extract citations from the assistant's response text and
        # emit CitationFound events. Bug #5 of the workflow audit:
        # explain records reported citations=0 even when answers had
        # URLs / FR / statute cites. The streaming dispatch path
        # populates `response_text` via the `+=` accumulator above; the
        # non-streaming dispatch path further down does the same. Wire
        # citation extraction here so both paths fire it before the
        # TurnSummary is built. Helper is silent when kaos-citations is
        # not installed.
        if response_text:
            from kaos_agents.grounding import emit_citations_for_text

            for citation_event in emit_citations_for_text(emitter, response_text):
                yield citation_event

        logger.debug(
            "agent.step6_complete: session=%s response_len=%d tool_calls=%d",
            session_id,
            len(response_text),
            len(tool_executions),
        )

        # Step 7: Update memory.
        #
        # MESSAGES gets the rendered string content for prompt assembly.
        # ACTIONS items keep the human-readable rendered string as
        # ``content`` (still useful in prompts) AND carry the structured
        # ToolExecution under ``metadata['tool_execution']`` so
        # downstream consumers (graph triple emitter in chunk B2, audit
        # hook, MCP memory-query tool) can read typed data without
        # re-parsing the rendered string.
        #
        # The assistant write is also gated on is_internal_iteration:
        # iterations 2+ of an AgenticLoop produce intermediate drafts
        # that the critic may reject; only the post-loop memory-turn
        # endpoint writes the canonical final assistant text. Tool
        # executions (ACTIONS section) DO persist on every iteration so
        # the next iteration's classifier + planner see what was tried.
        if response_text and not is_internal_iteration:
            memory.add(MemoryType.MESSAGES, f"assistant: {response_text}")
            emit_memory_added(MemoryType.MESSAGES.value, item_count=1)
        if tool_executions:
            for te in tool_executions:
                summary = f"Tool: {te.tool_name}({te.arguments}) → {te.result_summary}"
                memory.add(
                    MemoryType.ACTIONS,
                    summary,
                    metadata={"tool_execution": te.to_dict()},
                )
            yield emitter.emit(
                MemoryEvent,
                kind=MemoryEventKind.ADDED,
                section=MemoryType.ACTIONS.value,
                item_count=len(tool_executions),
            )

        # Step 8: Summarize (if needed), end turn, persist
        try:
            n_summarized = await memory.summarize_turn(model=self._model)
            if n_summarized > 0:
                logger.debug("agent.run: summarized %d sections", n_summarized)
        except Exception as exc:
            logger.warning("agent.run: summarization failed (non-fatal): %s", exc)

        memory.end_turn()
        await self._store.save(memory)
        logger.debug(
            "agent.step8_persist: session=%s total_tokens=%d",
            session_id,
            memory.total_tokens,
        )

        # Backfill per-tool cost attribution onto the executions before
        # we project them to wire-side summaries for TurnSummary. Builds
        # a fresh list of frozen :class:`ToolExecution` records — we
        # ``dataclasses.replace`` each one with the per-tool slice of
        # usage on top of the base shape.
        from dataclasses import replace as _dc_replace

        attributed_executions: list[ToolExecution] = []
        for te in tool_executions:
            usage = per_tool_usage.get(te.tool_name, ZERO_USAGE)
            if usage is ZERO_USAGE:
                attributed_executions.append(te)
                continue
            attributed_executions.append(
                _dc_replace(
                    te,
                    cost_usd=usage.cost_usd,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                )
            )

        # Project to wire-side summaries for the event stream.
        attributed_summaries = tuple(te.to_summary() for te in attributed_executions)

        turn_duration_ms = (time.monotonic() - turn_t0) * 1000.0
        yield emitter.span_complete(
            SpanSubject.TURN,
            span_id=turn_span_id,
            name=turn_name,
            duration_ms=turn_duration_ms,
            attributes={"turn_number": turn_number},
        )
        yield emitter.emit(
            TurnSummary,
            text=response_text,
            intent=intent.intent.value,
            tool_calls=attributed_summaries,
            tokens_used=turn_usage.total_tokens,
            cost_usd=turn_usage.cost_usd,
            input_tokens=turn_usage.input_tokens,
            output_tokens=turn_usage.output_tokens,
        )

    # ``turn()`` is inherited from :class:`KaosAgent`. The default
    # collects events from :meth:`run` and converts via
    # :func:`kaos_agents.runtime.events_to_response.events_to_response`.

    # -- Streaming dispatch (override in subclasses) ---------------------------

    async def _dispatch_streaming(
        self,
        intent: IntentResult,
        message: str,
        memory: SessionMemory,
        context_items: dict[MemoryType, list[Any]],
        emitter: EventEmitter,
    ) -> AsyncIterator[KaosEvent]:
        """Dispatch to the appropriate streaming handler based on intent.

        Yields KaosEvent instances. Subclasses override to add streaming
        for tool_use, research, plan handlers.

        Default implementation falls back to _dispatch() and yields
        the result as a single TextDelta.

        Pattern-mismatch detection (0.1.0a10): when the per-turn intent
        demands ``_handle_plan`` or ``_handle_research`` but the
        running agent class hasn't overridden the base implementation
        (which silently degrades to ``_handle_respond``), emit a typed
        ``PatternMismatch`` event and redirect to ``_handle_tool_use``
        so at least ReAct fires instead of returning a confident
        training-data answer with zero tool calls. The most common
        trigger: a session opened with ``pattern="chat"`` (the API
        default) whose per-turn message classifies as ``PLAN`` or
        ``RESEARCH``. See ``kaos-modules/docs/plans/
        kaos-agents-autonomy-improvement-1.md`` for the diagnosis.
        """
        # RESEARCH intent: stream FindingsAgent dispatch directly so
        # ``CitationFound`` events reach SSE / Citations panel consumers.
        # The non-streaming path (``_handle_research`` → tuple) collapses
        # per-finding citations into a single TextDelta and loses them;
        # the streaming form preserves the per-finding granularity.
        # Subclasses that override ``_handle_research_streaming`` get
        # picked up automatically (ResearchAgent has its own override).
        if intent.intent == IntentType.RESEARCH:
            async for event in self._handle_research_streaming(
                message, memory, context_items, emitter
            ):
                yield event
            return

        # Pattern-mismatch redirect — before the silent-fall-through bug
        # can fire. The detector returns (handler, mismatch_event) so the
        # event flows through the generator and reaches downstream
        # consumers (SSE stream, OTel hook, test event lists). The old
        # path called ``emitter.emit(PatternMismatch, ...)`` inside the
        # detector and discarded the return — that only populated active
        # ``collect_events()`` collectors (unit tests) but never yielded
        # the event to the run() loop's ``async for`` iterator, so
        # production stream consumers saw zero ``PatternMismatch`` events
        # even when the redirect fired.
        redirect_handler, mismatch_event = self._detect_pattern_mismatch(intent, emitter)
        if redirect_handler is not None:
            if mismatch_event is not None:
                yield mismatch_event
            dispatched_redirect = await redirect_handler(message, memory, context_items)
            if len(dispatched_redirect) == 3:
                response_text, tool_calls, usage = dispatched_redirect
            else:  # pragma: no cover — defensive for pre-Phase-5.0 mocks
                response_text, tool_calls = dispatched_redirect
                usage = ZERO_USAGE
            # Surface the redirected handler's tool calls + text via the
            # same shape the default path uses below.
            async for ev in self._yield_dispatched_events(
                response_text, tool_calls, usage, emitter
            ):
                yield ev
            return

        # Default: use the non-streaming handlers and wrap the result.
        # Pre-Phase-5.0 callers (and test mocks) may return a 2-tuple
        # without usage — accept both shapes so we don't force every
        # downstream test fixture to be rewritten at once.
        dispatched = await self._dispatch(intent, message, memory, context_items)
        if len(dispatched) == 3:
            response_text, tool_calls, usage = dispatched
        else:
            response_text, tool_calls = dispatched
            usage = ZERO_USAGE

        async for ev in self._yield_dispatched_events(response_text, tool_calls, usage, emitter):
            yield ev

    def _detect_pattern_mismatch(
        self,
        intent: IntentResult,
        emitter: EventEmitter,
    ) -> tuple[Any, Any]:
        """Return ``(redirect_handler, mismatch_event)`` when the per-turn
        intent demands a handler the agent class hasn't overridden, or
        ``(None, None)`` otherwise.

        The mismatch event is constructed via ``emitter.emit`` so it gets
        a real sequence number + session/run id + collector push (for
        ``collect_events()`` consumers), BUT the actual yielding to the
        stream is the caller's responsibility — ``_dispatch_streaming``
        yields ``mismatch_event`` before invoking the redirect so the
        event reaches SSE / OTel / live-test consumers, not just
        in-process collectors.

        Kept as an instance method so subclasses that DO override
        ``_handle_plan`` / ``_handle_research`` (i.e. ``PlanExecuteAgent``,
        ``ResearchAgent``) get the unmodified dispatch path —
        ``_handler_is_default`` returns ``False`` for them and the
        function returns ``(None, None)``.

        Returns ``(None, None)`` when:
        * the intent is satisfied by an overridden handler, OR
        * the intent is not in {PLAN, RESEARCH} (other intents have
          ``BaseAgent``-level handlers that do not silently degrade —
          RESPOND, CLARIFY, TOOL_USE).
        """
        if intent.intent == IntentType.PLAN and self._handler_is_default("_handle_plan"):
            recommended = "plan"
            classified = "plan"
        else:
            # RESEARCH no longer falls through here: BaseAgent's
            # _handle_research is now a real FindingsAgent-backed
            # default (closes CS-B2 hallucination / CS-B3 give-up
            # cliff), so the silent-fall-through-to-respond bug it
            # used to redirect away from no longer exists.
            return None, None

        agent_pattern = type(self).metadata().pattern
        rationale = (
            f"Per-turn intent classified as '{classified}' but agent class "
            f"{type(self).__name__} (pattern={agent_pattern!r}) does not "
            f"override _handle_{classified}. Pre-0.1.0a10 BaseAgent would "
            "have silently degraded to _handle_respond (no tools, no plan, "
            "training-data answer). Redirecting to _handle_tool_use so "
            "ReAct fires at minimum. Recommendation: re-open the session "
            f"with pattern='{recommended}' for the full PlanExecuteAgent / "
            "ResearchAgent surface."
        )
        mismatch_event = emitter.emit(
            PatternMismatch,
            classified_intent=classified,
            agent_pattern=agent_pattern,
            recommended_pattern=recommended,
            fallback_handler="_handle_tool_use",
            rationale=rationale,
        )
        return self._handle_tool_use, mismatch_event

    def _handler_is_default(self, name: str) -> bool:
        """True when ``type(self).<name>`` is the unmodified
        :class:`BaseAgent` implementation (i.e., no subclass override).

        Used by :meth:`_detect_pattern_mismatch` — when a handler is
        the BaseAgent default, the silent-fall-through-to-_handle_respond
        bug is about to fire and we should redirect instead.
        """
        cls_method = getattr(type(self), name, None)
        base_method = getattr(BaseAgent, name, None)
        if cls_method is None or base_method is None:
            return False
        # Compare underlying functions to see through @classmethod /
        # bound-method wrappers.
        return getattr(cls_method, "__func__", cls_method) is getattr(
            base_method, "__func__", base_method
        )

    async def _yield_dispatched_events(
        self,
        response_text: str,
        tool_calls: list[ToolExecution],
        usage: InvocationUsage,
        emitter: EventEmitter,
    ) -> AsyncIterator[KaosEvent]:
        """Emit the standard tool-call / TextDelta / UsageObserved
        trio for a non-streaming dispatch result.

        Extracted from :meth:`_dispatch_streaming` so the
        :meth:`_detect_pattern_mismatch` redirect path emits the same
        event shape as the default path.
        """
        # Yield tool call events if any
        for tc in tool_calls:
            tc_span = emitter.span_start(
                SpanSubject.TOOL_CALL,
                name=f"tool.{tc.tool_name}",
                attributes={
                    "tool_name": tc.tool_name,
                    "call_id": tc.tool_name,  # Use tool_name as call_id for backward compat
                    "arguments": tc.arguments,
                },
            )
            yield tc_span
            yield emitter.span_complete(
                SpanSubject.TOOL_CALL,
                span_id=tc_span.span_id,
                name=f"tool.{tc.tool_name}",
                duration_ms=0.0,
                attributes={
                    "tool_name": tc.tool_name,
                    "call_id": tc.tool_name,
                    "result_summary": tc.result_summary,
                    "is_error": tc.is_error,
                },
            )

        # Yield the response text
        if response_text:
            yield emitter.emit(TextDelta, content=response_text)
        # Citation extraction lives in the outer `run()` loop above
        # (single emit point) — the outer loop's async-for accumulates
        # the TextDelta this method just yielded.

        # Surface real usage from the handler's LLM invocations so the
        # turn loop can roll it into TurnComplete. Zero usage (no LLM
        # call) still emits — downstream consumers distinguish "nothing
        # happened" from "missing data".
        yield emitter.emit(
            UsageObserved,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
            cost_usd=usage.cost_usd,
            source="dispatch",
        )

    # -- Overridable dispatch handlers ---------------------------------------

    async def _classify(
        self,
        message: str,
        memory: SessionMemory,
        context_items: dict[MemoryType, list[Any]] | None = None,
    ) -> IntentResult:
        """Classify user intent. Override for custom classification."""
        # Build context text from assembled items for the classifier
        context_text = ""
        if context_items:
            parts = []
            for _mt, items in context_items.items():
                if items:
                    parts.append("\n".join(item.content for item in items))
            context_text = "\n".join(parts)

        # 0.1.0a17: surface the live tool-category catalog so the
        # classifier can reason about which category fits the user's
        # question instead of falling back to memory-only ``respond``
        # for verifiable real-world questions. Subclasses that hold a
        # KaosRuntime (ChatAgent, ResearchAgent, PlanExecuteAgent) read
        # it through ``self._runtime``; BaseAgent has no runtime
        # attribute so the helper returns ``""`` and the classifier
        # keeps its pre-fix behavior. See
        # :func:`render_tool_categories_for_classifier` for the
        # output shape and the senator-question regression note.
        from kaos_agents.context.classify import render_documents_for_classifier
        from kaos_agents.context.tool_catalog import render_tool_categories_for_classifier

        runtime = getattr(self, "_runtime", None)
        available_tool_categories = render_tool_categories_for_classifier(runtime)
        # Surface attached-document filenames so the LLM router can send
        # document-CONTENT questions to ``research`` while keeping turns
        # about the conversation itself (reactions to a prior answer) as
        # ``respond`` — see ClassifyIntentSignature's documents-and-
        # conversation rules. This replaces the old keyword-based
        # ``corpus_attached_promotion`` override (a substring match on
        # "find"/"what is" that misrouted meta turns into the corpus
        # retriever); routing is now an LLM decision over real evidence.
        documents_available = render_documents_for_classifier(memory)

        return await classify_intent(
            message,
            memory,
            model=self._model_for_role("classify"),
            context_text=context_text,
            available_tool_categories=available_tool_categories,
            documents_available=documents_available,
        )

    async def _dispatch(
        self,
        intent: IntentResult,
        message: str,
        memory: SessionMemory,
        context_items: dict[MemoryType, list[Any]],
    ) -> tuple[str, list[ToolExecution], InvocationUsage]:
        """Dispatch to the appropriate handler based on intent.

        Returns ``(response_text, tool_calls, usage)``. ``usage`` is the
        sum of token+cost spend across whatever sub-LLM-calls the handler
        made (:class:`InvocationUsage.ZERO_USAGE` when the handler
        bypassed the LLM entirely). Subclasses override specific
        handlers to add tool_use, research, plan.
        """
        if intent.intent == IntentType.RESPOND:
            return await self._handle_respond(message, memory, context_items)
        if intent.intent == IntentType.CLARIFY:
            return await self._handle_clarify(message, memory, context_items)
        if intent.intent == IntentType.TOOL_USE:
            return await self._handle_tool_use(message, memory, context_items)
        if intent.intent == IntentType.RESEARCH:
            return await self._handle_research(message, memory, context_items)
        if intent.intent == IntentType.PLAN:
            return await self._handle_plan(message, memory, context_items)

        # Fallback
        return await self._handle_respond(message, memory, context_items)

    async def _handle_respond(
        self,
        message: str,
        memory: SessionMemory,
        context_items: dict[MemoryType, list[Any]],
    ) -> tuple[str, list[ToolExecution], InvocationUsage]:
        """Handle simple conversational response. Uses a Call."""
        response, usage = await self._simple_respond(message, memory, context_items=context_items)
        return response, [], usage

    async def _handle_clarify(
        self,
        message: str,
        memory: SessionMemory,
        context_items: dict[MemoryType, list[Any]],
    ) -> tuple[str, list[ToolExecution], InvocationUsage]:
        """Handle clarification request."""
        response, usage = await self._simple_respond(
            message,
            memory,
            extra_instruction="The user's request is ambiguous. Ask a clarifying question.",
        )
        return response, [], usage

    async def _handle_tool_use(
        self,
        message: str,
        memory: SessionMemory,
        context_items: dict[MemoryType, list[Any]],
    ) -> tuple[str, list[ToolExecution], InvocationUsage]:
        """Handle tool-using request. Override in ChatAgent to use ReAct."""
        # BaseAgent falls back to simple response (no tools configured)
        return await self._handle_respond(message, memory, context_items)

    async def _handle_research(
        self,
        message: str,
        memory: SessionMemory,
        context_items: dict[MemoryType, list[Any]],
    ) -> tuple[str, list[ToolExecution], InvocationUsage]:
        """Handle research/document Q&A via the FindingsAgent default.

        Closes CS-B2 (hallucination) + CS-B3 (give-up cliff): when the
        session has attached documents, the in-memory DOCUMENTS section
        may have been redacted (corpus-stress fixtures) or summarized
        (large corpora) — the classifier reading that redacted text
        will hallucinate. The right move is to re-read the source
        bytes from the VFS, build a fresh ``DocumentView``, and let
        ``FindingsAgent`` ground the answer against the bytes.

        Non-streaming wrapper: drives :meth:`_run_findings_dispatch`
        and collapses its result to the legacy
        ``(answer, [], usage)`` tuple. Callers that want
        per-finding ``CitationFound`` events should use the streaming
        path (see :meth:`_handle_research_streaming`).

        Falls back to :meth:`_handle_respond` when no attached
        documents are resolvable (no DOCUMENTS items, or no VFS /
        runtime). The fallback preserves the historical behavior so
        agents without an attached corpus keep working.
        """
        findings_result, fallback_text, usage = await self._run_findings_dispatch(
            message, memory, context_items
        )
        if findings_result is None:
            if fallback_text is not None:
                return fallback_text, [], usage
            # No corpus to ground on — historical behavior.
            return await self._handle_respond(message, memory, context_items)
        answer = findings_result.answer
        if not answer:
            # FindingsAgent refused (no candidates / no relevant) —
            # surface the refusal reason so the user sees an honest
            # "I couldn't find that" rather than an empty string.
            refusal = findings_result.refusal
            if refusal is not None:
                answer = (
                    f"I couldn't ground that question in the attached documents ({refusal.reason})."
                )
            else:
                answer = "I couldn't ground that question in the attached documents."
        return answer, [], usage

    async def _handle_research_streaming(
        self,
        message: str,
        memory: SessionMemory,
        context_items: dict[MemoryType, list[Any]],
        emitter: EventEmitter,
    ) -> AsyncIterator[KaosEvent]:
        """Streaming variant of :meth:`_handle_research`.

        Yields:
        * ``Span(RESEARCH, START)`` / ``Span(RESEARCH, COMPLETE)`` boundary events
        * one ``CitationFound`` per surviving finding (with ``source_uri``
          set to the originating block_ref or filename when available)
        * a single ``TextDelta`` carrying the synthesized answer
        * ``UsageObserved`` with the filter+synthesis cost rollup

        On the no-corpus fallback path, emits a single ``TextDelta``
        + ``UsageObserved`` from :meth:`_simple_respond` (matching the
        pattern used by ``_handle_tool_use_streaming``'s fallback in
        :class:`ChatAgent`).
        """
        # SUBAGENT is the closest existing SpanSubject fit — FindingsAgent
        # genuinely is a sub-agent (selector → filter → synthesize) that the
        # outer agent delegates to. Telemetry parents land at the right
        # level in OTel without a new enum value.
        research_span = emitter.span_start(
            SpanSubject.SUBAGENT,
            name="research.findings_dispatch",
            attributes={"path": "findings_default"},
        )
        yield research_span

        findings_result, fallback_text, usage = await self._run_findings_dispatch(
            message, memory, context_items
        )

        if findings_result is None:
            text = fallback_text
            if text is None:
                # No DOCUMENTS / no VFS — simple respond, single TextDelta.
                text, usage = await self._simple_respond(
                    message, memory, context_items=context_items
                )
            if text:
                yield emitter.emit(TextDelta, content=text)
            yield emit_usage_observed(emitter, usage, source="research-fallback-respond")
            yield emitter.span_complete(
                SpanSubject.SUBAGENT,
                span_id=research_span.span_id,
                name="research.findings_dispatch",
                attributes={"findings": 0, "answer_chars": len(text or "")},
            )
            return

        # Surface the FindingsAgent run as an honest synthetic tool call
        # so ``response.tool_calls`` (and the Citations panel, and the
        # corpus-stress judge that grounds on tool trace) reflects that
        # retrieval actually happened. Without this, zero-tool-call
        # answers look like fabrications even when they're correctly
        # grounded by the dispatch.
        tc_span = emitter.span_start(
            SpanSubject.TOOL_CALL,
            name="tool.kaos-agent-findings-dispatch",
            attributes={
                "tool_name": "kaos-agent-findings-dispatch",
                "arguments": (
                    ("question", message[:200]),
                    ("selector", "every_sentence_selector"),
                ),
            },
        )
        # Set the call_id to the TOOL_CALL span's own span_id so the matching
        # span_complete below resolves to the same id (the recorder falls back
        # to payload.span_id when attrs.call_id is absent; span_complete reuses
        # tc_span.span_id, so omitting attrs.call_id on both sides merges them).
        yield tc_span

        # Findings path — emit one CitationFound per surviving finding.
        # The finding's ``block_ref`` plus the ``source_uri`` lookup
        # together give the SPA Citations panel everything it needs to
        # back-link to the source AST.
        source_uri_for_block: dict[str, str] = {}
        for item in memory.get(MemoryType.DOCUMENTS):
            meta_uri = item.metadata.get("uri") or item.metadata.get("filename") or ""
            if meta_uri:
                source_uri_for_block[meta_uri] = meta_uri

        for finding in findings_result.findings:
            candidate = finding.candidate
            block_ref = candidate.block_ref or ""
            citation_uri = _build_citation_uri(
                source_uri=candidate.source_uri,
                block_ref=block_ref,
                finding_id=candidate.finding_id,
            )
            yield emitter.emit(
                CitationFound,
                claim=candidate.text,
                source_uri=citation_uri,
                confidence=float(finding.relevance),
                verified=True,
            )

        # Close the synthetic tool-call span — populates response.tool_calls
        # with a "kaos-agent-findings-dispatch" entry (corpus-stress judge
        # reads ``response.tool_calls`` via _render_tool_trace, and our
        # entry matches the "findings" family pattern in
        # ``_assert_retrieval_tool``).
        result_summary = (
            f"FindingsAgent: enumerated={findings_result.total_enumerated} "
            f"filtered={findings_result.total_filtered} "
            f"cost=${findings_result.total_cost_usd:.4f} "
            f"answer_chars={len(findings_result.answer or '')}"
        )
        yield emitter.span_complete(
            SpanSubject.TOOL_CALL,
            span_id=tc_span.span_id,
            name="tool.kaos-agent-findings-dispatch",
            attributes={
                "tool_name": "kaos-agent-findings-dispatch",
                "result_summary": result_summary,
                "is_error": False,
                "cost_usd": findings_result.total_cost_usd,
            },
        )

        if findings_result.answer:
            yield emitter.emit(TextDelta, content=findings_result.answer)

        yield emit_usage_observed(emitter, usage, source="research-findings")
        yield emitter.span_complete(
            SpanSubject.SUBAGENT,
            span_id=research_span.span_id,
            name="research.findings_dispatch",
            attributes={
                "findings": len(findings_result.findings),
                "enumerated": findings_result.total_enumerated,
                "filtered": findings_result.total_filtered,
                "answer_chars": len(findings_result.answer or ""),
                "cost_usd": findings_result.total_cost_usd,
            },
        )

    async def _run_findings_dispatch(
        self,
        message: str,
        memory: SessionMemory,
        context_items: dict[MemoryType, list[Any]],
    ) -> tuple[Any | None, str | None, InvocationUsage]:
        """Resolve attached documents + run the FindingsAgent pipeline.

        Returns a 3-tuple ``(findings_result, fallback_text, usage)``:

        * ``findings_result`` — a ``FindingsResult`` when the dispatch
          ran; ``None`` when no resolvable corpus was found OR the
          FindingsAgent failed.
        * ``fallback_text`` — pre-resolved fallback answer (only set
          when the corpus is unresolvable AND a simple-respond would
          be wasteful, e.g. settings forbid LLM calls). Usually
          ``None`` — callers should run their own simple-respond
          fallback to keep responsibility local.
        * ``usage`` — ``InvocationUsage`` reflecting filter+synthesis
          spend (``ZERO_USAGE`` when no LLM call was made).

        Subclasses can override to inject a different selector /
        model / corpus assembly strategy. The default selects
        every-sentence on the merged DocumentView and uses the
        agent's configured ``_model`` for synthesis with the
        settings default for the cheap filter pass.
        """
        # Find DOCUMENTS in session memory — the SPA + corpus-stress
        # fixtures both populate this section on file upload.
        docs_items = memory.get(MemoryType.DOCUMENTS)
        if not docs_items:
            logger.debug("base_agent._run_findings_dispatch: no DOCUMENTS items, skipping")
            return None, None, ZERO_USAGE

        # Build the merged DocumentView + underlying ContentDocument +
        # sentence segmenter. Text-like items re-read VFS bytes for
        # ground truth; binary items hit the eager pre-flight parser
        # (kaos-pdf / kaos-office) when item.content is headline-only.
        bundle = await self._resolve_corpus_view_with_document(docs_items)
        if bundle is None:
            logger.debug(
                "base_agent._run_findings_dispatch: no resolvable DocumentView, "
                "falling through to simple respond"
            )
            return None, None, ZERO_USAGE
        full_view, full_document, segmenter, block_id_to_source_uri = bundle

        # Retrieval planner: pick the narrowing strategy + typed probes.
        # Skip the LLM call (force strategy=NONE) for corpora the semantic
        # filter can scan in full.
        from kaos_agents.patterns.retrieval import (
            LLMRetrievalPlanner,
            RetrievalPlanResult,
            RetrievalStrategy,
            apply_retrieval_plan,
        )

        # Lexical narrowing (ngram / token / BM25) is a lexical gate in
        # front of a vocabulary-robust semantic filter: it trades recall
        # for cost. So make that trade against the thing it actually
        # trades against — the cost budget — not a proxy like document or
        # sentence count (which ignore the model's per-call cost and the
        # session's budget, the other two terms that decide whether a
        # full scan is affordable). Estimate the full-scan filter cost
        # (its real driver is the number of filter chunks) and prefer a
        # full, recall-complete scan whenever it fits the budget; narrow
        # only when a full scan would blow it. This scales across corpus
        # size, model, and budget. (NDA-matrix P4/P8/P10: a ~450-sentence
        # 5-NDA deal room — well under any reasonable budget — was being
        # narrowed to 7 sentences, dropping the answer before the filter
        # saw it.)
        # Filter batch size — the unit of both the cost estimate below
        # and the FindingsAgent run further down (kept in one place so
        # the estimate can never drift from the actual batching).
        findings_chunk_size = 20
        plan_floor = int(getattr(self._settings, "retrieval_plan_floor", 5) or 5)
        # Full-scan budget: the boundary between "small deal room, scan it
        # all" and "large corpus, narrow first". Calibrated against the
        # corpus-stress tier: a ~450-sentence 5-NDA deal room full-scans
        # for ~$0.18 (recall-complete, needed for vocabulary-mismatch
        # queries like "auto-renewal"); a ~1200-sentence needle-in-25-
        # distractors haystack would cost ~$0.50 to full-scan, so it
        # narrows instead — and its needles are lexically distinctive, so
        # BM25 narrowing finds them cheaply. $0.25 splits the two.
        full_scan_budget_usd = float(
            getattr(self._settings, "findings_full_scan_budget_usd", 0.25) or 0.25
        )
        # Measured unit cost of one filter chunk (short relevance
        # classification over ``chunk_size`` sentences) — calibrated from
        # the corpus-stress tier (a 1228-sentence / 62-chunk full scan
        # cost ~$0.50, i.e. ~$0.008/chunk on Sonnet-class). A physical,
        # measurable quantity; if it under-predicts, the gate full-scans a
        # corpus that overruns budget, so err high, not low.
        filter_cost_per_call_usd = float(
            getattr(self._settings, "findings_filter_cost_per_call_usd", 0.008) or 0.008
        )
        try:
            full_scan_sentences = len(full_view.sentences)
        except Exception:
            full_scan_sentences = 0
        decision = _decide_full_scan(
            n_docs=len(docs_items),
            n_sentences=full_scan_sentences,
            chunk_size=findings_chunk_size,
            budget_usd=full_scan_budget_usd,
            cost_per_call_usd=filter_cost_per_call_usd,
            plan_floor=plan_floor,
        )
        planner_usage_cost = 0.0
        planner_usage_tokens = 0
        if decision.full_scan:
            plan = RetrievalPlanResult(
                strategy=RetrievalStrategy.NONE,
                reasoning=decision.reason,
            )
        else:
            plan_model = (
                getattr(self._settings, "retrieval_plan_model", None)
                or getattr(self._settings, "default_llm_model", None)
                or self._model
            )
            corpus_summary = self._summarize_corpus_for_planner(docs_items)
            try:
                planner = LLMRetrievalPlanner(model=plan_model)
                plan = await planner.plan(question=message, corpus_summary=corpus_summary)
                if plan.usage is not None:
                    planner_usage_cost = float(getattr(plan.usage, "cost_usd", 0.0) or 0.0)
                    planner_usage_tokens = int(getattr(plan.usage, "total_tokens", 0) or 0)
            except Exception:
                logger.exception(
                    "base_agent._run_findings_dispatch: planner failed — "
                    "falling back to strategy=NONE"
                )
                plan = RetrievalPlanResult(
                    strategy=RetrievalStrategy.NONE,
                    reasoning="planner Call raised; degraded to NONE",
                )

        # Apply the plan — mechanical narrowing, no LLM.
        view, apply_result = await apply_retrieval_plan(
            plan,
            full_view=full_view,
            full_document=full_document,
            docs_items=docs_items,
            memory=memory,
            sentence_segmenter=segmenter,
        )
        logger.debug(
            "base_agent._run_findings_dispatch: "
            "strategy=%s applied=%s kept=%d/%d planner_cost=$%.4f",
            plan.strategy.value,
            apply_result.strategy.value,
            apply_result.kept,
            len(docs_items),
            planner_usage_cost,
        )

        # Run FindingsAgent on the narrowed view.
        from kaos_agents._llm_imports import require_llm_core

        require_llm_core()
        from kaos_agents.patterns.findings import (
            FindingCandidate,
            FindingsAgent,
            every_sentence_selector,
        )

        filter_model = getattr(self._settings, "default_llm_model", None) or self._model
        synthesis_model = self._model or filter_model

        # Adapter: wrap the pure selector so each emitted candidate
        # carries its originating-doc source_uri. The selector itself
        # remains a pure view-function (kaos-content stays unaware of
        # multi-doc provenance). The join is via the top-level body
        # index extracted from the candidate's block_ref JSON pointer
        # (e.g. ``#/body/12/children/3`` → 12), used to index into
        # ``view.document.body`` for the actual block object, whose
        # ``id()`` is the lookup key in the block_id_to_source_uri
        # map built at merge time. ``id()`` keying lets the lookup
        # survive ``apply_retrieval_plan`` narrowing — which rebuilds
        # ``view.document`` with a SUBSET of blocks at NEW positional
        # indices but reuses the same immutable block objects by
        # reference. Without this join the synthesis LLM can't tell
        # which file a finding came from across a multi-doc corpus
        # (NDA-matrix P3 regression, 2026-05-27).
        import re as _re

        _BODY_IDX_RE = _re.compile(r"^#/body/(\d+)")

        def _block_to_uri(narrowed_view: Any, block_ref: str | None) -> str | None:
            if not block_ref:
                return None
            m = _BODY_IDX_RE.match(block_ref)
            if m is None:
                return None
            idx = int(m.group(1))
            body = getattr(getattr(narrowed_view, "document", None), "body", ())
            if idx < 0 or idx >= len(body):
                return None
            return block_id_to_source_uri.get(id(body[idx]))

        def _selector_with_source_uri(view: Any, question: str) -> Any:
            for cand in every_sentence_selector(view, question):
                uri = _block_to_uri(view, cand.block_ref)
                if uri is None:
                    yield cand
                else:
                    yield FindingCandidate(
                        finding_id=cand.finding_id,
                        text=cand.text,
                        block_ref=cand.block_ref,
                        char_span=cand.char_span,
                        section_title=cand.section_title,
                        page=cand.page,
                        injection_suspected=cand.injection_suspected,
                        source_uri=uri,
                    )

        agent = FindingsAgent(
            selector=_selector_with_source_uri,
            filter_model=filter_model,
            synthesis_model=synthesis_model,
            chunk_size=findings_chunk_size,
            num_parallel=3,
            relevance_threshold=0.4,
            # No per-dispatch cost cap here: the budget gate only routes
            # *small* corpora to full-scan (large ones narrow), so the
            # full-scan path is inherently cheap, and the loop-level cost
            # cap is the real runaway guard. An inner cap here would
            # truncate a full scan mid-corpus and return an empty answer
            # (the corpus-stress regression: enumerated=1228 → $0.50 cap →
            # answer_chars=0) — worse than narrowing.
        )

        try:
            result = await agent.run(message, view)
        except Exception:
            logger.exception(
                "base_agent._run_findings_dispatch: FindingsAgent.run failed; "
                "falling through to simple respond"
            )
            return None, None, ZERO_USAGE

        # Recall-safe widen-on-empty. The retrieval planner's lexical
        # narrowing (ngram / token / BM25) is a *speculative* cost
        # optimization; the FindingsAgent semantic filter is the actual
        # relevance authority. A speculative narrowing must never be the
        # reason the answer is unreachable — when the user's vocabulary
        # ("auto-renewal", "which state's law governs") has no lexical
        # overlap with the document's ("shall terminate upon", "governed
        # by the laws of ..."), the lexical step drops the answer before
        # the vocabulary-robust filter ever sees it (NDA-matrix P4/P8/P10
        # silent-miss). So: when we actually narrowed AND the filter then
        # found nothing relevant — a *recall* miss, NOT a budget stop —
        # re-run once on the full corpus view. That is exactly
        # ``strategy=NONE``, the recall floor sub-``plan_floor`` corpora
        # already use; the agent's selector is view-agnostic so the same
        # agent re-runs on ``full_view`` unchanged. The planner's choice
        # becomes a fast-path, not a gate: right → we saved tokens, wrong
        # → the loop recovers. Cost is paid only on the failure path.
        extra_cost = 0.0
        extra_tokens = 0
        narrowed = apply_result.strategy is not RetrievalStrategy.NONE
        if narrowed and _findings_recall_miss(result):
            logger.debug(
                "base_agent._run_findings_dispatch: widen-on-empty — "
                "narrowed strategy=%s refused (%s); re-running on full "
                "corpus view (recall floor)",
                apply_result.strategy.value,
                result.refusal.reason if result.refusal else "?",
            )
            extra_cost = result.filter_cost_usd + result.synthesis_cost_usd
            extra_tokens = result.filter_tokens + result.synthesis_tokens
            try:
                result = await agent.run(message, full_view)
            except Exception:
                logger.exception(
                    "base_agent._run_findings_dispatch: widen-on-empty "
                    "re-run failed; keeping the narrowed refusal"
                )

        total_cost = (
            result.filter_cost_usd + result.synthesis_cost_usd + planner_usage_cost + extra_cost
        )
        total_tokens = (
            result.filter_tokens + result.synthesis_tokens + planner_usage_tokens + extra_tokens
        )
        usage = InvocationUsage(
            input_tokens=0,
            output_tokens=0,
            total_tokens=total_tokens,
            cost_usd=total_cost,
        )
        return result, None, usage

    def _summarize_corpus_for_planner(self, docs_items: list[Any]) -> str:
        """One-line corpus summary for the retrieval planner Signature.

        Counts by mime family + total docs. Cheap; no LLM call. The
        planner uses this to choose strategy + top_k — e.g. 50 docs
        of mixed mime → BM25 strategy at top_k=15.
        """
        from collections import Counter

        mime_groups: Counter[str] = Counter()
        for item in docs_items:
            mime = (item.metadata or {}).get("mime_type", "") or ""
            if "pdf" in mime:
                mime_groups["PDF"] += 1
            elif "wordprocessing" in mime or "docx" in mime:
                mime_groups["DOCX"] += 1
            elif "spreadsheet" in mime or "xlsx" in mime:
                mime_groups["XLSX"] += 1
            elif "presentation" in mime or "pptx" in mime:
                mime_groups["PPTX"] += 1
            elif "html" in mime:
                mime_groups["HTML"] += 1
            elif "json" in mime:
                mime_groups["JSON"] += 1
            elif mime.startswith("text/"):
                mime_groups["TEXT"] += 1
            else:
                mime_groups["OTHER"] += 1

        parts = ", ".join(f"{count} {fmt}" for fmt, count in mime_groups.most_common())
        return f"{len(docs_items)} docs ({parts})" if parts else f"{len(docs_items)} docs"

    @staticmethod
    def _looks_like_headline_only(content: str) -> bool:
        """Detect the SPA + corpus-stress headline-only shape for binary docs.

        Production SPA pre-extracts DOCX / PDF text at upload time so
        ``item.content`` is a multi-KB blob of real text. The
        corpus-stress fixture (and any caller that uploads bytes
        without pre-extracting) leaves ``item.content`` as a short
        header line of the form
        ``"filename: ... | path: ... | size_bytes: ... | content_type: ..."``.
        That signal is precise enough to trigger eager parsing on the
        FindingsAgent dispatch path without false-positiving on real
        body text.
        """
        if not content:
            return True
        # The exact shape the SPA upload pipeline + corpus_fixtures emits.
        return "size_bytes:" in content and len(content) < 500

    @staticmethod
    def _ocr_pdf_bytes_to_content_document(
        filename: str,
        body: bytes,
    ) -> Any | None:
        """OCR fallback for image-only PDFs that yield no text layer.

        Used when ``parse_pdf_bytes`` returns a ContentDocument with an
        empty body — i.e. the PDF is scanned and has no extractable
        text. Renders each page via kaos-pdf + Tesseract and emits one
        Paragraph per OCR line plus a ``[page N]`` marker between pages
        so the FindingsAgent dispatch has real text to enumerate over.

        Returns ``None`` when (a) kaos-pdf isn't installed, (b)
        Tesseract isn't on the host, or (c) OCR yields no text. The
        caller falls back to the empty parse result.
        """
        import tempfile
        from pathlib import Path

        try:
            from kaos_content.model.blocks import Paragraph
            from kaos_content.model.document import ContentDocument
            from kaos_content.model.inlines import Text
            from kaos_pdf import (
                TesseractEngine,
                TesseractNotInstalledError,
                get_page_count,
                render_page,
            )
        except ImportError:
            return None

        try:
            engine: Any = TesseractEngine()
        except TesseractNotInstalledError:
            logger.debug(
                "base_agent._ocr_pdf_bytes: tesseract not installed; "
                "skipping OCR fallback for filename=%r",
                filename,
            )
            return None

        # Opt-in VLM escalation: wrap Tesseract in a TieredOCREngine that sends
        # low-confidence / garbled pages to a vision model. Off by default
        # (costs live API calls); degrades to Tesseract-only when the [vision]
        # extra is absent.
        settings = KaosAgentSettings()
        if settings.ocr_vlm_escalation:
            try:
                from kaos_llm_core.vision import ocr_page as _vision_probe  # noqa: F401

                from kaos_agents.runtime.ocr_engines import TieredOCREngine, VlmOcrEngine

                engine = TieredOCREngine(
                    engine,
                    VlmOcrEngine(settings.ocr_vlm_model),
                    max_escalations=settings.ocr_vlm_max_pages,
                )
            except ImportError:
                logger.debug(
                    "base_agent._ocr_pdf_bytes: VLM escalation enabled but "
                    "kaos-llm-core[vision] is not installed; using Tesseract "
                    "only (install kaos-agents[vision] to enable)",
                )

        blocks: list[Any] = []
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
                tmp.write(body)
                tmp.flush()
                path = Path(tmp.name)
                n_pages = get_page_count(path)
                for page_idx in range(n_pages):
                    image = render_page(path, page_idx, dpi=300)
                    ocr = engine.extract_sync(image)
                    page_text = (ocr.text or "").strip()
                    if not page_text:
                        continue
                    blocks.append(Paragraph(children=(Text(value=f"[page {page_idx + 1}]"),)))
                    for raw_line in page_text.splitlines():
                        line = raw_line.strip()
                        if line:
                            blocks.append(Paragraph(children=(Text(value=line),)))
        except TesseractNotInstalledError:
            # pytesseract / system tesseract missing — install via
            # `kaos-pdf[ocr]` to enable this fallback. Treat as a
            # configuration miss rather than an exception.
            logger.debug(
                "base_agent._ocr_pdf_bytes: pytesseract not installed; "
                "skipping OCR fallback for filename=%r (install kaos-pdf[ocr])",
                filename,
            )
            return None
        except Exception:
            logger.exception(
                "base_agent._ocr_pdf_bytes: OCR fallback raised on filename=%r — skipping",
                filename,
            )
            return None

        if not blocks:
            return None
        return ContentDocument(body=tuple(blocks))

    @staticmethod
    def _parse_binary_bytes_to_content_document(
        filename: str,
        mime: str,
        body: bytes,
    ) -> Any | None:
        """Best-effort re-parse of binary VFS bytes into a ContentDocument.

        Option A (eager pre-flight extraction) — when the agent finds a
        DOCUMENTS item whose ``item.content`` is headline-only (the
        SPA's pre-upload state OR the corpus-stress fixture shape) and
        whose mime is a binary office / PDF format, parse the bytes
        in-process so :class:`FindingsAgent` can ground on the real
        document body rather than the headline metadata.

        PDFs use the bytes-native ``parse_pdf_bytes`` (no temp file
        round-trip). DOCX / PPTX / XLSX go through a ``NamedTemporaryFile``
        because their parsers are path-only today; the temp file is
        immediately deleted via the context manager. Returns ``None``
        when (a) the parser dep isn't installed, (b) the parse raises,
        or (c) the mime isn't one we handle here — the caller falls
        back to ``item.content`` so the dispatch keeps going.
        """
        import tempfile
        from pathlib import Path

        try:
            if "pdf" in mime:
                from kaos_pdf import parse_pdf_bytes

                doc = parse_pdf_bytes(body, filename=filename)
                # Scanned PDFs (no text layer) yield an empty body.
                # Without an OCR fallback the FindingsAgent dispatch
                # enumerates 0 candidates and synthesis emits "(empty)"
                # (corpus-stress S03). Try OCR before returning.
                if not getattr(doc, "body", None):
                    ocr_doc = BaseAgent._ocr_pdf_bytes_to_content_document(
                        filename=filename,
                        body=body,
                    )
                    if ocr_doc is not None:
                        return ocr_doc
                return doc
            if (
                "wordprocessingml" in mime
                or "officedocument.wordprocessingml" in mime
                or filename.lower().endswith(".docx")
            ):
                from kaos_office import parse_docx

                with tempfile.NamedTemporaryFile(suffix=".docx", delete=True) as tmp:
                    tmp.write(body)
                    tmp.flush()
                    return parse_docx(Path(tmp.name))
            if "presentationml" in mime or filename.lower().endswith(".pptx"):
                from kaos_office import parse_pptx

                with tempfile.NamedTemporaryFile(suffix=".pptx", delete=True) as tmp:
                    tmp.write(body)
                    tmp.flush()
                    return parse_pptx(Path(tmp.name))
            if "spreadsheetml" in mime or filename.lower().endswith(".xlsx"):
                # XLSX returns a TabularDocument — different shape from
                # ContentDocument. We coerce to ContentDocument by
                # serialising its rows as one paragraph per row so
                # FindingsAgent's sentence selector has a non-trivial
                # candidate set. Native TabularDocument handling is a
                # follow-up if richer cell-level grounding is needed.
                from kaos_content.model.blocks import Paragraph
                from kaos_content.model.document import ContentDocument
                from kaos_content.model.inlines import Text
                from kaos_office import parse_xlsx

                with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=True) as tmp:
                    tmp.write(body)
                    tmp.flush()
                    tabular = parse_xlsx(Path(tmp.name))

                blocks: list[Paragraph] = []
                # TabularDocument exposes `.tables` (a sequence of
                # Table value-types); each Table has `.rows` (sequence
                # of tuples). Render each row as a tab-joined paragraph.
                for table in getattr(tabular, "tables", []) or []:
                    title = getattr(table, "name", "") or ""
                    if title:
                        blocks.append(Paragraph(children=(Text(value=f"[sheet: {title}]"),)))
                    for row in getattr(table, "rows", []) or []:
                        cells = "\t".join(str(c) for c in row if c is not None)
                        if cells.strip():
                            blocks.append(Paragraph(children=(Text(value=cells),)))
                if not blocks:
                    return None
                return ContentDocument(body=tuple(blocks))
        except ImportError:
            logger.debug(
                "base_agent._parse_binary_bytes: parser dep missing for "
                "mime=%r filename=%r — falling back to item.content",
                mime,
                filename,
            )
            return None
        except Exception:
            logger.exception(
                "base_agent._parse_binary_bytes: parser raised on "
                "mime=%r filename=%r — falling back to item.content",
                mime,
                filename,
            )
            return None
        return None

    async def _build_corpus_view_from_documents(
        self,
        docs_items: list[Any],
    ) -> Any | None:
        """Merge ``DOCUMENTS`` section items into one :class:`DocumentView`.

        Thin compatibility wrapper around
        :meth:`_resolve_corpus_view_with_document`. Returns only the view
        (legacy callers don't need the underlying document). The applier
        path uses the richer accessor to get all three artifacts at once.

        Returns ``None`` when no usable content was assembled.
        """
        bundle = await self._resolve_corpus_view_with_document(docs_items)
        return bundle[0] if bundle is not None else None  # type: ignore[index]

    async def _resolve_corpus_view_with_document(
        self,
        docs_items: list[Any],
    ) -> tuple[Any, Any, Any, dict[int, str]] | None:
        """Merge ``DOCUMENTS`` items into ``(view, document, segmenter, block_id_to_source_uri)``.

        Single-pass builder used by both the legacy view-only accessor
        and the retrieval-planner applier (which needs the document
        AST for ``kaos_content.search.search_document`` and the
        segmenter to rebuild a narrowed view).

        Text-like items (``mime_type`` starts with ``text/`` or is
        ``application/json``) are re-parsed from their VFS bytes
        when possible. Binary items fall back to the already-extracted
        ``item.content`` unless they look headline-only, in which case
        kaos-pdf / kaos-office parse the VFS bytes (Option A eager
        pre-flight extraction).

        ``block_id_to_source_uri`` maps the ``id()`` of each
        top-level merged-body block object to a stable identifier
        for the originating document. The identifier is, in priority
        order: ``ContentDocument.metadata.source.uri`` (rendered as
        the bare filename) if present, else
        ``ContentDocument.metadata.title``, else the DOCUMENTS-item
        filename / uri, else ``"(unnamed)"``. The lookup key is
        ``id(block)`` rather than the body index because the
        :mod:`kaos_agents.patterns.retrieval.apply` narrowing step
        rebuilds the merged document with a SUBSET of the original
        blocks at NEW positional indices, but it reuses the same
        immutable block objects by reference — so ``id()`` stays
        stable across narrowing where positional indices do not.

        This map is the join key the FindingsAgent dispatch uses to
        back-fill :attr:`FindingCandidate.source_uri` after the
        per-doc merge flattens the originating metadata into a
        single ``ContentDocument`` (which has empty top-level
        metadata because ``ContentDocument`` is the wrong place to
        encode "stitched from N source documents" provenance —
        that's a boundary concern owned here in the dispatch).
        Without this map the synthesis LLM cannot tell which file a
        candidate sentence came from across a multi-doc corpus
        (NDA-matrix P3 regression, 2026-05-27).

        Returns ``None`` when no usable content was assembled.
        """
        try:
            from kaos_content import parse_plain_text
            from kaos_content.model.blocks import Paragraph
            from kaos_content.model.document import ContentDocument
            from kaos_content.model.inlines import Text
            from kaos_content.parsers.html import parse_html
            from kaos_content.views.document_view import DocumentView
            from kaos_nlp_core._defaults import get_default_punkt_tokenizer
        except ImportError:
            logger.warning(
                "base_agent._build_corpus_view_from_documents: kaos_content / "
                "kaos_nlp_core not available; skipping findings dispatch"
            )
            return None

        # Annotated as ``list[Any]`` because parsed binary / HTML / plain-text
        # documents emit a mix of block types (Paragraph, Heading, BlockQuote
        # for HTML; Paragraph + List for plain text). The downstream
        # ContentDocument constructor and DocumentView accept any block type.
        blocks: list[Any] = []
        # Per-block source-uri map: id(block) → originating doc id.
        # Built incrementally as each item contributes blocks; consumed by
        # the FindingsAgent dispatch to back-fill
        # FindingCandidate.source_uri (NDA-matrix P3 fix, 2026-05-27).
        # Keyed by ``id(block)`` instead of positional index so the
        # lookup survives the apply_retrieval_plan narrowing step
        # (which renumbers positions but preserves block identity).
        block_id_to_source_uri: dict[int, str] = {}

        for item in docs_items:
            meta = item.metadata
            filename = meta.get("filename") or meta.get("uri") or "(unnamed)"
            mime = meta.get("mime_type", "")
            vfs_path = meta.get("vfs_path", "")

            text: str | None = None
            binary_doc: Any | None = None
            # ``_runtime`` is assigned by subclasses (ChatAgent etc.) — use
            # getattr so BaseAgent itself remains usable when no agent
            # was constructed with a runtime (e.g. pure-LLM smoke runs).
            runtime = getattr(self, "_runtime", None)
            runtime_vfs = getattr(runtime, "vfs", None) if runtime is not None else None
            if vfs_path and runtime_vfs is not None:
                # Read once + content-sniff. The manifest mime may LIE
                # (extension spoof S02, manifest-mime spoof S17) so we
                # trust the byte signature over the declared mime. Falls
                # through to declared mime when the detector is missing.
                try:
                    raw = await runtime_vfs.read(vfs_path)
                except Exception:
                    logger.debug(
                        "base_agent: VFS read failed for %s; using item.content",
                        vfs_path,
                    )
                    raw = None

                sniffed_mime = mime
                sniffed_group = ""
                if raw is not None:
                    try:
                        from kaos_nlp_core.content_type import detect as _ct_detect

                        ct = _ct_detect(raw[:65536])
                        sniffed_mime = ct.mime_type or mime
                        sniffed_group = ct.group or ""
                    except Exception:
                        # Detector unavailable / failed — fall through
                        # to declared mime + filename-based heuristics.
                        pass

                # Decide path on sniffed mime/group.
                is_text_format = sniffed_mime.startswith("text/") or sniffed_mime in (
                    "application/json",
                    "application/xml",
                )
                is_binary_doc = sniffed_group in {"pdf", "office-docx", "office-pptx"} or any(
                    tag in sniffed_mime
                    for tag in (
                        "pdf",
                        "wordprocessingml",
                        "presentationml",
                        "spreadsheetml",
                    )
                )

                if is_text_format and raw is not None:
                    # Text-like format: decode for the format-aware parsers below.
                    text = raw.decode("utf-8", errors="replace")
                    # Update mime so the downstream "html" / "json" branches
                    # see the sniffed type, not the lying manifest.
                    mime = sniffed_mime
                elif is_binary_doc and raw is not None:
                    # Binary format (signal from bytes regardless of manifest):
                    # eager-parse through kaos-pdf / kaos-office. Skips the
                    # headline-only gate because the manifest may have already
                    # mislead the SPA upload pipeline into NOT pre-extracting.
                    binary_doc = self._parse_binary_bytes_to_content_document(
                        filename=filename,
                        mime=sniffed_mime,
                        body=raw,
                    )
                elif self._looks_like_headline_only(item.content) and raw is not None:
                    # Declared binary mime (sniffer didn't recognize as
                    # PDF / office / text) + no pre-extracted body. Try
                    # the parser anyway based on declared mime — covers
                    # XLSX (sniffer reports the generic OPC group) and
                    # any other format the sniffer doesn't classify but
                    # the parser may still handle.
                    binary_doc = self._parse_binary_bytes_to_content_document(
                        filename=filename,
                        mime=mime,
                        body=raw,
                    )

            # Resolve the originating-doc identifier for this item.
            # ``binary_doc`` / parsed text path may set a richer
            # identifier from kaos-content metadata; default is the
            # upload filename.
            item_source_uri = _source_uri_for_item(item, filename, binary_doc)

            # Headline / label so the synthesis output can refer to
            # which document a finding came from. Also stamp the
            # header block with the resolved source uri so candidates
            # the selector emits from this paragraph (e.g. the
            # "=== filename.docx ===" line) carry the right
            # source_uri instead of being orphan-attributed.
            header_block = Paragraph(children=(Text(value=f"=== {filename} ==="),))
            blocks.append(header_block)
            block_id_to_source_uri[id(header_block)] = item_source_uri

            def _stamp_blocks(start: int, end_exclusive: int, uri: str) -> None:
                for blk in blocks[start:end_exclusive]:
                    block_id_to_source_uri[id(blk)] = uri

            if binary_doc is not None:
                # Parsed binary → extend blocks with the real body.
                body_start = len(blocks)
                blocks.extend(binary_doc.body)
                _stamp_blocks(body_start, len(blocks), item_source_uri)
                continue

            if text is not None:
                # Format-aware parse: HTML → ContentDocument, JSON → one
                # line per key/value pair, plain text → kaos_content
                # plain-text parser.
                if "html" in mime:
                    try:
                        parsed_doc = parse_html(text)
                        body_start = len(blocks)
                        blocks.extend(parsed_doc.body)
                        # Re-resolve in case the HTML parser gave us
                        # a richer title than the raw filename.
                        item_source_uri = _source_uri_for_item(item, filename, parsed_doc)
                        # Also stamp the header block we already added.
                        block_id_to_source_uri[id(header_block)] = item_source_uri
                        _stamp_blocks(body_start, len(blocks), item_source_uri)
                        continue
                    except Exception:
                        logger.debug("base_agent: parse_html failed for %s", filename)
                if "json" in mime:
                    try:
                        import json as _json

                        obj = _json.loads(text)
                        pretty = _json.dumps(obj, indent=2)
                    except Exception:
                        pretty = text
                    body_start = len(blocks)
                    for line in pretty.splitlines():
                        if line.strip():
                            blocks.append(Paragraph(children=(Text(value=line),)))
                    _stamp_blocks(body_start, len(blocks), item_source_uri)
                    continue
                try:
                    parsed_doc = parse_plain_text(text)
                    body_start = len(blocks)
                    blocks.extend(parsed_doc.body)
                    _stamp_blocks(body_start, len(blocks), item_source_uri)
                    continue
                except Exception:
                    body_start = len(blocks)
                    blocks.append(Paragraph(children=(Text(value=text),)))
                    _stamp_blocks(body_start, len(blocks), item_source_uri)
                    continue

            # Fallback: use the already-extracted item.content as-is.
            body_text = item.content or ""
            if body_text:
                body_start = len(blocks)
                # Split on lines so the segmenter has paragraph boundaries.
                for line in body_text.splitlines():
                    if line.strip():
                        blocks.append(Paragraph(children=(Text(value=line),)))
                _stamp_blocks(body_start, len(blocks), item_source_uri)

        if not blocks:
            return None
        document = ContentDocument(body=tuple(blocks))
        segmenter = get_default_punkt_tokenizer()
        view = DocumentView(document, sentence_segmenter=segmenter)
        return view, document, segmenter, block_id_to_source_uri

    async def _handle_plan(
        self,
        message: str,
        memory: SessionMemory,
        context_items: dict[MemoryType, list[Any]],
    ) -> tuple[str, list[ToolExecution], InvocationUsage]:
        """Handle multi-step plan. Override in PlanExecuteAgent."""
        return await self._handle_respond(message, memory, context_items)

    # -- Internal helpers ----------------------------------------------------

    async def _simple_respond(
        self,
        message: str,
        memory: SessionMemory,
        *,
        extra_instruction: str = "",
        context_items: dict[MemoryType, list[Any]] | None = None,
    ) -> tuple[str, InvocationUsage]:
        """Generate a simple text response via Call.

        Returns ``(response_text, usage)`` so callers can record token
        spend. Pre-Phase-5.0 this returned just ``str`` and the agent
        shipped ``tokens_used=0`` in every ``TurnComplete``; the usage
        is now provider-reported (pulled from ``Invocation.usage``).
        """
        from kaos_agents._llm_imports import require_llm_core

        require_llm_core()
        from kaos_llm_core import Call

        # Use pre-assembled context if available, otherwise build from memory
        if context_items:
            parts = []
            for mt, items in context_items.items():
                if items:
                    parts.append(
                        f"=== {mt.value.upper()} ===\n" + "\n".join(i.content for i in items)
                    )
            history = "\n\n".join(parts) if parts else "(new conversation)"
        else:
            recent = memory.get_recent(MemoryType.MESSAGES, FALLBACK_RECENT_MESSAGES)
            history = "\n".join(item.content for item in recent) if recent else "(new conversation)"

        instructions = self.instructions or _DEFAULT_RESPOND_INSTRUCTION
        if extra_instruction:
            instructions = f"{instructions} {extra_instruction}"

        # Use the default JSONCodec (native structured output via the
        # provider's JSON-schema / function-calling path). The earlier
        # override to ChatCodec — meant to dodge a 30K → 3K truncation
        # observed on Sonnet 4.6 with JSON-wrapped long outputs —
        # leaked `[response]` openers and hallucinated `[/response]`
        # closers from instruction-tuned models (Haiku 4.5 reliably,
        # Sonnet/Opus occasionally) into the UI. Modern Claude 4.x /
        # GPT-5.x / Gemini 2.5 have first-class structured-output
        # paths that don't truncate this way; if a JSON-side truncation
        # regresses, file it as a JSONCodec bug in kaos-llm-core rather
        # than working around it with text scaffolding here.
        # NO few-shot examples on the conversational respond path. The
        # codecs render each few-shot example as a literal user/assistant
        # message pair interleaved before the real turn
        # (kaos_llm_core.codecs.json_codec.encode), so from the model's
        # view the examples ARE prior conversation turns — indistinguishable
        # from real history. On a self-referential turn ("do you hear what
        # you just said?") the model then reports an example's content as
        # something it actually said, confabulating the conversation
        # (2026-06-02: FRCP / "Thanks, that's helpful!" leaked from the old
        # respond examples). The "answer directly, don't hedge" guidance the
        # examples used to carry now lives in the RespondSignature docstring
        # + instructions, which do not pollute the apparent history. See
        # docs/design/2026-06-02-agentic-routing-and-transcript-grounding.md.
        call = Call(
            RespondSignature,
            model=self._model_for_role("respond"),
            instructions=instructions,
        )
        # ``.invoke()`` returns the full Invocation so we can read
        # ``invocation.usage`` — the bare ``await call(...)`` path is
        # slightly cheaper but throws the usage record on the floor.
        invocation = await call.invoke(message=message, conversation_history=history)
        text = str(getattr(invocation.output, "response", "")) if invocation.output else ""
        # Defense-in-depth: strip any scratchpad-tag closers that a
        # non-JSON codec (or a model that hallucinated them inside a
        # JSON string field) left in the response body. ChatCodec
        # historically anchored only openers; this guards against the
        # symptom even if the codec gets reverted.
        text = _STRIP_SCRATCHPAD_RE.sub("", text).strip()
        return text, InvocationUsage.from_invocation(invocation)


# ---------------------------------------------------------------------------
# Event-to-response conversion (used by turn() backward compat)
# ---------------------------------------------------------------------------


# Event-stream → AgentResponse conversion lives in
# :mod:`kaos_agents.runtime.events_to_response` so :class:`KaosAgent`'s
# default :meth:`KaosAgent.turn` can use it without depending on
# this module. The previous private ``_events_to_response`` helper
# was inlined here pre-refactor; it's now the canonical
# :func:`kaos_agents.runtime.events_to_response.events_to_response`.
