"""The SQL agent's pipeline: one question in, one verified statement run, or a refusal.

The steps (docs/sql-agent-plan.md):

1. Question. The prompt enhancer rewrites it as one complete, precise question, and restates a
   follow-up (model: ``sql-enhancer``). In a large scope the intent agent then picks the families
   whose view cards the writer sees (model: ``sql-intent``). For a wide view the column prune
   agent picks the columns to show (model: ``sql-column-pruner``, called from ``get_view_semantics``).
2-5. The writer (model: ``sql-writer``) picks views, loads semantics, resolves codes with its tools
   and gives a structured answer: the SQL and the views used.
6. Static check. The writer's answer goes through an output function that runs checks 1 to 7. A
   failure goes back to the model as a retry.
7. Evaluation. Checks 8 to 10 run in the proxy (no model). Then the evaluator (model:
   ``sql-evaluator``) back-translates in TWO calls: the first sees only the SQL and the semantics and
   says what the SQL returns; the second compares that text with the question and judges the view
   choice. Verdict: pass, fail or unsure.
8. Run. Only this code, never a model, asks the proxy to run the statement, and only after a pass.

On a fail the reason goes back to the writer for ONE repair, and the new statement is checked again
in full. On a second fail, on unsure, or when the model or the proxy does not answer, nothing runs
and the user is told why: the pipeline fails closed.

The result is one JSON object (the run's answer text). It never holds a row.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import (
    Agent,
    CachePoint,
    ModelRetry,
    RunContext,
    UsageLimits,
    capture_run_messages,
)
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse

from decode.agent.deps import AgentDeps
from decode.config.settings import settings
from decode.observability.cost import run_cost_usd
from decode.runtime.events import event_writer
from decode.tools import askuser
from decode.tools import sql as tools
from decode.tools.agent import run_subagent
from sqlcheck import checks
from sqlcheck.index import Index

logger = logging.getLogger(__name__)

PROMPT_VERSION = "21"  # change it when a prompt in agents/builtin/sql-*.md, in this file or in a tool's text changes
BACK_TRANSLATION = "back_translation"
VIEW_CHOICE = "view_choice"

TAG_VIEW = "view not found"
TAG_MEANING = "meaning missing"
TAG_WRITER = "writer error"
TAG_EVALUATOR = "evaluator miss"  # set when a user marks a passed answer as wrong
TAG_DATA = "data"
TAGS = (TAG_VIEW, TAG_MEANING, TAG_WRITER, TAG_EVALUATOR, TAG_DATA)

NOT_AVAILABLE = "The data service is not available now. Nothing was run. Try again later."
MODEL_FAILED = "The model did not give a usable answer. Nothing was run."


class WriterOutput(BaseModel):
    """The writer's structured answer: a statement, or why there is none."""

    answerable: bool = Field(description="False when no statement must be written.")
    sql: str = Field("", description="The one PostgreSQL SELECT. Empty when answerable is false.")
    views_used: list[str] = Field(
        default_factory=list, description="The views the statement reads."
    )
    dropped_filters: list[str] = Field(
        default_factory=list,
        description="Views whose default filter the question itself asked to drop. Usually empty.",
    )
    metrics_used: list[str] = Field(
        default_factory=list,
        description="The metrics of the semantic layer that the statement computes. Usually empty.",
    )
    rules_used: list[str] = Field(
        default_factory=list,
        description="The ids of the house rules that the statement follows. Empty when none applies.",
    )
    reason: str = Field(
        "", description="When answerable is false: one or two sentences for the user."
    )
    failure_tag: Literal["", "view not found", "meaning missing", "data"] = Field(
        "", description="When answerable is false: which kind of refusal it is."
    )


class MetricFilter(BaseModel):
    column: str = Field(description="A column of the metric's view, exactly as listed.")
    op: Literal["=", "<>", ">", ">=", "<", "<="]
    value: str = Field(description="The value as the question writes it; a date as YYYY-MM-DD.")


class MetricPick(BaseModel):
    """The metric agent's first answer: the one view whose metrics the question asks for, if any."""

    use: bool = Field(description="True only when the rules allow it. When in doubt: false.")
    view: str = Field("", description="The view of those metrics, exactly as listed.")


class MetricPlan(BaseModel):
    """The metric agent's second answer: whether the view's metrics answer the whole question, and how."""

    use: bool = Field(description="True only when the rules allow it. When in doubt: false.")
    metrics: list[str] = Field(default_factory=list, description="Metric names, in the order asked.")
    group_by: list[str] = Field(
        default_factory=list, description="Columns of the metric's view to show, in the order asked."
    )
    filters: list[MetricFilter] = Field(default_factory=list)


class Intent(BaseModel):
    """The intent agent's answer: the families whose views the question can need."""

    families: list[str]


class Judgement(BaseModel):
    """The evaluator's second call: the description against the question, and the view choice."""

    back_translation: Literal["pass", "fail", "unsure"]
    view_choice: Literal["pass", "fail", "unsure"]
    reason: str


@dataclass
class Verdict:
    verdict: Literal["pass", "fail", "unsure"]
    reason: str
    failed_checks: list[str] = field(default_factory=list)


class Unavailable(Exception):
    """The proxy did not answer: fail closed."""


# --- prompts built by code ---------------------------------------------------------------------------


def restate_prompt(history: list[str], follow_up: str) -> str:
    """The enhancer's prompt: the question alone, or the new message with the questions before it.
    Not labelled a follow-up: on 2026-12-15 "TELL ME FIVE CUSTOMER NUMBERS", a question of its own,
    took "in INR" from the question before it and came back empty."""
    if not history:
        return f"Question:\n{follow_up}"
    earlier = "\n".join(f"{n}. {text}" for n, text in enumerate(history, start=1))
    return f"Earlier questions:\n{earlier}\n\nNew message:\n{follow_up}"


def intent_prompt(question: str, index: Index) -> str:
    """The intent agent's prompt: the question and every family with what it holds and its views."""
    lines = []
    for family in sorted(index.families):
        views = sorted(v.name for v in index.views.values() if v.family == family)
        about = index.families[family] or "no description"
        lines.append(f"- {family}: {about} Views: {', '.join(views)}.")
    return f"Question:\n{question}\n\nFamilies:\n" + "\n".join(lines)


def _meaning(label: str, description: str) -> str:
    """A column's meaning for the metric agent, cut to 160 characters. Nothing when it only repeats
    the business name: many meanings do, and they would double the prompt for no gain."""
    text = " ".join(description.split())
    if not text or text.lower().rstrip(".") == label.strip().lower().rstrip("."):
        return ""
    return f" | {text[:160]}"


def metric_pick_prompt(question: str, index: Index) -> list[Any]:
    """The metric agent's FIRST prompt: every view that has metrics, with its metrics and NO column.
    Every question pays for this prompt, so it must stay small however many views have metrics
    (with the columns of eleven views it was 77,000 characters; measured on 2026-12-01)."""
    blocks = [
        "\n".join([f"## {view.name}: {view.use_when}"] + [f"- {m.name}: {m.description}" for m in view.metrics])
        for view in sorted(index.views.values(), key=lambda v: v.name)
        if view.metrics
    ]
    rules = tools.rules_text(index.version, index.rules_for())
    head = "Task PICK.\n\nViews with metrics:\n\n" + "\n\n".join(blocks) + (f"\n\n{rules}" if rules else "")
    return [head, CachePoint(), f"Question:\n{question}"]


def metric_prompt(question: str, index: Index, view_name: str) -> list[Any]:
    """The metric agent's SECOND prompt: the one view it picked, with its metrics and its columns,
    then the question. The first part is the same for every question on that view, so it ends at
    a cache point."""
    view = index.views[view_name]
    lines = [f"## {view.name}: {view.use_when}", "Metrics:"]
    lines += [f"- {m.name}: {m.description}{tools.metric_limits(m)}" for m in view.metrics]
    lines.append("Columns (name | type | business name | meaning):")
    lines += [
        f"- {f.name} | {f.datatype} | {f.label}"
        + _meaning(f.label, f.description)
        + (" | code column" if index.code_pair(view.name, f.name) else "")
        for f in view.fields.values()
    ]
    rules = tools.rules_text(index.version, [r for r in index.rules if r.applies({view.name: view})])
    if rules:
        lines += ["", rules]
    return ["Task PLAN.\n\nThe view:\n\n" + "\n".join(lines), CachePoint(), f"Question:\n{question}"]


def describe_prompt(sql: str, semantics: str, code_meanings: str) -> str:
    """The prompt of the evaluator's FIRST call. It has no question argument on purpose: the model
    that says what the SQL returns must not see the question."""
    codes = f"\n\nCode meanings:\n{code_meanings}" if code_meanings else ""
    return f"Task DESCRIBE.\n\nStatement:\n{sql}\n\nMeaning of the views and columns:\n{semantics}{codes}"


def compare_prompt(
    question: str,
    description: str,
    views: list[str],
    applied: list[str],
    dropped: list[str],
    cards: str,
    lines: str = "",
) -> list[Any]:
    """The prompt of the evaluator's SECOND call: the question against the first call's description.
    The view cards are the same for every question of a role and are most of the prompt, so they
    come first and end at a cache point: the next question within a few minutes reads them from
    the cache (measured 2026-12-01: this call was 3 cents of a 12.6 cent question)."""
    # With ``lines`` the store is large: ``lines`` holds one line for EVERY view and never changes,
    # and ``cards`` holds the full cards of the families in play only.
    head = [f"Task COMPARE.\n\nAll views:\n{cards}", CachePoint()]
    if lines:
        head = [
            f"Task COMPARE.\n\nEvery view, one line each:\n{lines}",
            CachePoint(),
            f"The full cards of the views in the families of this question and statement:\n{cards}",
            CachePoint(),
        ]
    return [
        *head,
        f"Question:\n{question}\n\n"
        f"What the statement returns:\n{description}\n\n"
        f"Views it reads: {', '.join(views)}\n"
        f"Default filters it applies: {'; '.join(applied) or 'none'}\n"
        f"Default filters it drops: {', '.join(dropped) or 'none'}",
    ]


def repair_prompt(verdict: Verdict) -> str:
    checks_text = ", ".join(verdict.failed_checks) or "none named"
    return (
        "The evaluation agent rejected your statement.\n"
        f"Reason: {verdict.reason}\nFailed checks: {checks_text}\n"
        "Correct exactly this and give the whole answer again. If the question cannot be answered "
        "from the views, answer with answerable false."
    )


# --- the pipeline -------------------------------------------------------------------------------------


class Pipeline:
    def __init__(
        self,
        agent: Agent[AgentDeps, Any],
        deps: AgentDeps,
        *,
        events_jsonl: Path | None = None,
        max_requests: int | None = None,
        messages: list[ModelMessage] | None = None,
    ) -> None:
        self.agent = agent
        self.deps = deps
        self.events_jsonl = events_jsonl
        self._pruned_logged: set[str] = set()
        self.max_requests = max_requests or settings.sql_writer_max_requests
        self.messages = (
            messages if messages is not None else []
        )  # every model message, for the cost
        self.index: Index | None = None
        self.families: frozenset[str] | None = None  # what the intent agent chose in this run

    def judge_families(self, views: list[str]) -> frozenset[str] | None:
        """The families whose full view cards the evaluator gets: those of the statement's views and
        those the intent agent chose. ``None`` on a small store: every card in full, as before.
        On a large store the evaluator still sees EVERY view, as one line: it must be able to say
        that a view in a family the writer never saw fits the question better."""
        index = self.index
        assert index is not None
        limit = settings.sql_intent_min_views
        if not limit or len(index.views) <= limit:
            return None
        return frozenset({index.views[v].family for v in views} | (self.families or frozenset()))

    def log_pruned(self) -> None:
        """One line for each wide view that the column prune agent cut in this run, once: what it
        picked and what was kept. Without it nobody can tell if a needed column was dropped."""
        index = self.index
        # The prune agent runs inside the writer's tool call, so its messages are collected here.
        self.spent("sql-column-pruner", tools.take_prune_messages())
        for view, (picked, kept) in tools.pruned_views().items():
            if view in self._pruned_logged:
                continue
            self._pruned_logged.add(view)
            total = len(index.views[view].fields) if index is not None and view in index.views else 0
            self.log("prune", view=view, columns=total, picked=sorted(picked), kept=sorted(kept))

    def spent(self, stage: str, messages: list[ModelMessage]) -> None:
        """Add one agent's model messages to the run's messages (the cost of the run is counted from
        them), and write one ``usage`` line: what this stage read, wrote and cost."""
        self.messages.extend(messages)
        responses = [m for m in messages if isinstance(m, ModelResponse)]
        if responses:
            self.log(
                "usage",
                stage=stage,
                requests=len(responses),
                input=sum(r.usage.input_tokens or 0 for r in responses),
                cache_read=sum(r.usage.cache_read_tokens or 0 for r in responses),
                cache_write=sum(r.usage.cache_write_tokens or 0 for r in responses),
                output=sum(r.usage.output_tokens or 0 for r in responses),
                cost_usd=run_cost_usd(responses),
            )

    def log(self, step: str, **data: Any) -> None:
        """One line of the pipeline's own steps in the run's event log. The evals read these lines."""
        logger.debug("sql pipeline %s %s", step, data)
        if self.events_jsonl is None:
            return
        record = {"type": "pipeline", "step": step, "at": round(time.time(), 3), **data}
        try:
            self.events_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with self.events_jsonl.open("a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning(
                "could not append to the events log %s", self.events_jsonl, exc_info=True
            )

    async def _child(self, persona: str, prompt: str | list[Any], output_type: Any = None) -> Any:
        """One subagent call with fresh context: it sees ``prompt`` and its own persona, nothing else."""
        result = await run_subagent(
            SimpleNamespace(deps=self.deps),  # type: ignore[arg-type]
            persona,
            prompt,
            output_type=output_type,
        )
        self.spent(persona, result.new_messages())
        return result.output

    # step 1
    async def restate(self, question: str, history: list[str]) -> str:
        """The prompt enhancer: the question as one complete, precise question. A follow-up is
        restated from the questions before it. With the enhancer off the question stays as typed."""
        if not settings.sql_enhancer:
            return question
        enhanced = str(await self._child("sql-enhancer", restate_prompt(history, question))).strip()
        # An empty answer, one far longer than the question, or one with a blank line (on 2026-12-15 a
        # reply held its reasoning, then "Rewritten question: ...") is not a rewrite: keep the original.
        if not enhanced or len(enhanced) > 3 * len(question) + 300 or "\n\n" in enhanced:
            return question
        return enhanced

    async def choose_families(self, question: str) -> frozenset[str] | None:
        """The intent agent: the families whose view cards the writer sees. ``None`` means all of
        them: the scope is small, the agent is off, or its answer names no known family."""
        index = self.index
        assert index is not None
        limit = settings.sql_intent_min_views
        if not limit or len(index.views) <= limit or len(index.families) < 2:
            return None
        answer: Intent = await self._child(
            "sql-intent", intent_prompt(question, index), output_type=Intent
        )
        chosen = frozenset(name for name in answer.families if name in index.families)
        self.log("intent", families=sorted(chosen), asked_for=answer.families[:20])
        return chosen or None

    async def code_value(self, view: str, column: str, words: str) -> str | None:
        """The one code value of ``view.column`` that ``words`` name: the code whose description
        is exactly these words, in any case, or else the code value that is exactly these words.
        ``None`` when there is no such single value, or the code list cannot be read. It never
        takes the nearest one: "active" must not become "inactive"."""
        words = words.strip()
        try:
            data = await tools.proxy_get("codes", {"view": view, "column": column, "q": words})
            exact = [c for c in data["codes"] if str(c["description"]).strip().lower() == words.lower()]
            if len(exact) != 1:
                data = await tools.proxy_get(
                    "codes", {"view": view, "column": column, "q": "", "value": words}
                )
                exact = [c for c in data["codes"] if str(c["value"]) == words]
        except (tools.ProxyError, KeyError, TypeError):
            return None
        return str(exact[0]["value"]) if len(exact) == 1 else None

    async def from_metric(self, question: str) -> WriterOutput | None:
        """The metric path: a small model call picks the view whose metrics the question asks for, a
        second one says with which columns and filters, and code builds the statement. ``None`` means that the writer must answer: there is no
        metric, the agent said no or failed, or what it chose cannot be built or fails a check.
        A statement from here goes through the database checks and the judge like any other."""
        index = self.index
        assert index is not None
        if not settings.sql_metric_answers or not any(v.metrics for v in index.views.values()):
            return None
        try:
            pick: MetricPick = await self._child(
                "sql-metric", metric_pick_prompt(question, index), output_type=MetricPick
            )
            view = index.views.get(pick.view.strip().upper()) if pick.use else None
            if view is None or not view.metrics:
                self.log("metric_plan", used=False, why="the agent picked no view with a metric")
                return None
            plan: MetricPlan = await self._child(
                "sql-metric", metric_prompt(question, index, view.name), output_type=MetricPlan
            )
        except Exception:  # a failed side step must not cost the user the answer
            logger.warning("the metric agent failed; the writer answers", exc_info=True)
            self.log("metric_plan", used=False, why="the metric agent failed")
            return None
        if not plan.use or not plan.metrics:
            self.log("metric_plan", used=False, why="the agent said no")
            return None
        # A filter on a code column carries the words of the question ("Active"). The code list
        # gives the code value; with no single value for the words, the writer answers.
        found = index.metric(plan.metrics[0])
        filters: list[tuple[str, str, str]] = []
        looked_up: set[str] = set()
        for flt in plan.filters:
            value = flt.value
            if found is not None and index.code_pair(found[0].name, flt.column.upper()):
                code = await self.code_value(found[0].name, flt.column.upper(), flt.value)
                if code is None:
                    self.log(
                        "metric_plan",
                        used=False,
                        why=f"no single code value of {flt.column} for {flt.value!r}",
                    )
                    return None
                value = code
                looked_up.add(flt.column.upper())
            filters.append((flt.column, flt.op, value))
        try:
            sql = checks.metric_statement(
                index, plan.metrics, plan.group_by, filters, looked_up=looked_up
            )
        except ValueError as exc:
            self.log("metric_plan", used=False, why=str(exc))
            return None
        report = checks.static_checks(sql, index, max_rows=settings.sql_max_rows)
        if report.ok:
            report.failures += checks.check_metrics(report, index, plan.metrics)
        names = [m.upper() for m in plan.metrics]
        self.log("static_check", ok=report.ok, failed=report.failed(), sql=sql, metrics=names)
        if not report.ok:
            self.log("metric_plan", used=False, why="the built statement failed a check")
            return None
        self.log("metric_plan", used=True, metrics=names, group_by=plan.group_by)
        return WriterOutput(answerable=True, sql=sql, views_used=report.views, metrics_used=names)

    # steps 2 to 6
    async def write(
        self, prompt: str, history: list[ModelMessage] | None = None
    ) -> tuple[WriterOutput, list[ModelMessage]]:
        """Run the writer. Its answer passes through the static checks before it is accepted."""
        index = self.index
        assert index is not None
        pipeline = self

        def give_answer(ctx: RunContext[AgentDeps], answer: WriterOutput) -> WriterOutput:
            """Give your answer: the statement, or why there is none."""
            del ctx
            if not answer.answerable:
                if not answer.reason.strip() or not answer.failure_tag:
                    raise ModelRetry("With answerable false, give a reason and a failure_tag.")
                pipeline.log("writer_refused", tag=answer.failure_tag)
                return answer
            report = checks.static_checks(
                answer.sql,
                index,
                dropped_filters=answer.dropped_filters,
                max_rows=settings.sql_max_rows,
            )
            # A metric the writer names must be in the statement with its fixed expression.
            if report.ok and answer.metrics_used:
                report.failures += checks.check_metrics(report, index, answer.metrics_used)
            # A rule the writer names must be a house rule of this run: an answer cannot cite a rule
            # that does not exist.
            known = {r.id for r in index.rules}
            unknown = [r for r in answer.rules_used if r not in known]
            if unknown:
                raise ModelRetry(
                    f"rules_used names no house rule: {', '.join(unknown)}. Use the ids from list_views."
                )
            pipeline.log(
                "static_check",
                ok=report.ok,
                failed=report.failed(),
                sql=answer.sql,
                metrics=[m.upper() for m in answer.metrics_used],
            )
            if report.failures:
                lines = "\n".join(f"- {f.check}: {f.message}" for f in report.failures)
                raise ModelRetry(
                    f"The static check failed. Correct the statement and give the whole answer again.\n{lines}"
                )
            answer.views_used = report.views
            return answer

        extra: dict[str, Any] = {}
        if self.events_jsonl is not None:
            extra["event_stream_handler"] = event_writer(self.events_jsonl)
        # A run that stops at the step limit, or fails, has no result to read its messages from.
        # The capture holds them, so its model calls still count in the cost of the run.
        with capture_run_messages() as captured:
            try:
                result = await self.agent.run(
                    prompt,
                    deps=self.deps,
                    output_type=give_answer,
                    message_history=history,
                    usage_limits=UsageLimits(request_limit=self.max_requests),
                    **extra,
                )
            except BaseException:
                self.spent("sql-writer", list(captured[len(history or []) :]))
                self.spent("sql-column-pruner", tools.take_prune_messages())
                raise
        self.spent("sql-writer", result.new_messages())
        return result.output, result.all_messages()

    # step 7
    async def evaluate(self, question: str, sql: str, dropped: list[str]) -> Verdict:
        """Checks 8 to 12 on a statement. Never sees the writer's messages."""
        index = self.index
        assert index is not None
        try:
            checked = await tools.proxy_post("check", {"sql": sql, "dropped_filters": dropped})
        except tools.ProxyError as exc:
            raise Unavailable(str(exc)) from exc
        if not checked["ok"]:
            failures = checked["failures"]
            return Verdict(
                "fail",
                " ".join(f["message"] for f in failures)[:900],
                list(dict.fromkeys(f["check"] for f in failures)),
            )
        report = checks.static_checks(
            sql, index, dropped_filters=dropped, max_rows=settings.sql_max_rows
        )
        meanings: list[str] = []
        used: dict[tuple[str, str], list[str]] = {}
        for view, column, literal in checks.code_filters(report, index):
            used.setdefault((view.name, column), []).append(str(literal))
        for (view_name, column), literals in used.items():
            try:
                data = await tools.proxy_get(
                    "codes", {"view": view_name, "column": column, "q": ""}
                )
                known = {str(c["value"]): c["description"] for c in data["codes"]}
                # The list is capped, so a value far down a long list is not in it: ask for each
                # value that the statement filters on by itself. Without this the evaluator cannot
                # say what the value means, and a correct statement is refused.
                for literal in dict.fromkeys(literals):
                    if literal not in known:
                        one = await tools.proxy_get(
                            "codes",
                            {"view": view_name, "column": column, "q": "", "value": literal},
                        )
                        known.update(
                            (str(c["value"]), c["description"])
                            for c in one["codes"]
                            if str(c["value"]) == literal
                        )
            except tools.ProxyError as exc:
                raise Unavailable(str(exc)) from exc
            first = list(dict.fromkeys(v for v in literals if v in known))
            order = first + [v for v in known if v not in first]
            values = ", ".join(f"'{v}' = {known[v]}" for v in order)
            if data.get("more"):
                values += " (the code list has more values than are shown here)"
                self.log("code_list_cut", view=view_name, column=column, shown=len(known), used=first)
            meanings.append(f"{view_name}.{column}: {values}")
        description = str(
            await self._child(
                "sql-evaluator",
                describe_prompt(
                    sql,
                    tools.view_semantics(index, report.views, columns=checks.columns_read(report)),
                    "\n".join(meanings),
                ),
            )
        )
        applied = [
            f"{view.name}: {flt.column} {flt.op} '{flt.value}'"
            for view in (index.views[name] for name in report.views)
            for flt in view.default_filters
            if view.name not in {d.upper() for d in dropped}
        ]
        families = self.judge_families(report.views)
        judgement: Judgement = await self._child(
            "sql-evaluator",
            compare_prompt(
                question,
                description,
                report.views,
                applied,
                dropped,
                # EVERY view of the user's role, not only the families the intent agent chose for
                # the writer: the evaluator must be able to say that a view in a family the writer
                # never saw fits the question better. On a large store every view is one line, and
                # the full cards are those of the families in play.
                tools.view_cards(index, families),
                tools.view_lines(index) if families is not None else "",
            ),
            output_type=Judgement,
        )
        self.log("back_translation", description=description[:1500])
        failed = [
            name
            for name, value in (
                (BACK_TRANSLATION, judgement.back_translation),
                (VIEW_CHOICE, judgement.view_choice),
            )
            if value != "pass"
        ]
        values = {judgement.back_translation, judgement.view_choice}
        verdict = "fail" if "fail" in values else "unsure" if "unsure" in values else "pass"
        return Verdict(verdict, judgement.reason.strip()[:900], failed)

    async def record(self, sql: str, dropped: list[str], verdict: Verdict) -> Verdict:
        """Give the verdict to the proxy. The proxy's answer is the verdict that counts."""
        try:
            entry = await tools.proxy_post(
                "verdict", {"sql": sql, "dropped_filters": dropped, **asdict(verdict)}
            )
        except tools.ProxyError as exc:
            raise Unavailable(str(exc)) from exc
        return Verdict(entry["verdict"], entry["reason"], list(entry["failed_checks"]))

    # the whole question
    async def answer(self, question: str, history: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "refused",
            "question": question,
            "restated": question,
            "message": "",
            "sql": "",
            "views": [],
            "dropped_filters": [],
            "verdict": None,
            "tag": "",
            "repairs": 0,
            "prompt_version": PROMPT_VERSION,
            "checker_version": checks.CHECKER_VERSION,
        }

        def refuse(message: str, tag: str) -> dict[str, Any]:
            out.update(status="refused", message=message, tag=tag)
            self.log("refused", tag=tag, message=message)
            return out

        def with_answers(text: str) -> str:
            """The question with the user's answers to the clarifying question of this run. The judge
            checks the statement against this, and the cache of verified statements keys on it: a
            statement that follows an answer is not the statement for the bare question."""
            return text + "".join(
                f"\n\nThe agent asked the user: {q}\nThe user answered: {a}" for q, a in askuser.ANSWERED
            )

        askuser.ANSWERED.clear()

        try:
            try:
                self.index = await tools.load_index()
            except tools.ProxyError as exc:
                raise Unavailable(str(exc)) from exc
            out["semantic_version"] = self.index.version
            # Before any model call: an equal question that was verified under the same versions. The
            # proxy runs its statement again for fresh rows; no model sees that statement. The
            # question is looked up first as it was typed: a complete question inside a conversation
            # needs no restating, and a restating model can change its words.
            stamp = {"prompt_version": PROMPT_VERSION, "model": settings.active_model}

            async def cached(text: str) -> dict[str, Any]:
                try:
                    return await tools.proxy_post(
                        "cached",
                        {"question": text, **stamp},
                        timeout=2 * settings.sql_proxy_timeout_s,
                    )
                except tools.ProxyError as exc:
                    raise Unavailable(str(exc)) from exc

            hit = await cached(question)
            restated = question
            if not hit.get("hit"):
                restated = await self.restate(question, history)
                if restated != question:
                    self.log("restated", question=restated)
                if restated != question:
                    hit = await cached(restated)
            out["restated"] = restated
            if hit.get("hit"):
                self.log("cache_hit", sql=hit["sql"], status=hit["status"])
                out.update(
                    sql=hit["sql"],
                    dropped_filters=hit["dropped_filters"],
                    verdict=hit["verdict"],
                    cached=True,
                    views=checks.static_checks(
                        hit["sql"],
                        self.index,
                        dropped_filters=hit["dropped_filters"],
                        max_rows=settings.sql_max_rows,
                    ).views,
                )
                if hit["status"] == "ok":
                    out.update(status="answered", row_count=hit["row_count"], lane="short")
                else:
                    out.update(status="queued", lane="long", job_id=hit.get("job_id", ""))
                return out

            # First the metric path: when published metrics answer the whole question, code builds
            # the statement and the writer is not called. The judge must pass it, or the writer
            # starts from the question as if this path was never tried.
            by_metric = await self.from_metric(restated)
            if by_metric is not None:
                verdict = await self.record(
                    by_metric.sql, [], await self.evaluate(restated, by_metric.sql, [])
                )
                self.log("verdict", attempt=0, sql=by_metric.sql, **asdict(verdict))
                if verdict.verdict != "pass":
                    self.log("metric_fallback", verdict=verdict.verdict, reason=verdict.reason[:300])
                    by_metric = None
            if by_metric is not None:
                written = by_metric
                out.update(
                    sql=written.sql, views=written.views_used, verdict=asdict(verdict), by_metric=True
                )
            else:
                # The intent agent narrows the view cards, and the tools learn the question (the
                # column prune agent needs it).
                self.families = await self.choose_families(restated)
                tools.set_question(restated, self.families)
                written, messages = await self.write(restated)
                self.log_pruned()
            for attempt in (1, 2) if by_metric is None else ():
                if not written.answerable:
                    return refuse(written.reason.strip(), written.failure_tag or TAG_MEANING)
                out.update(
                    sql=written.sql,
                    views=written.views_used,
                    dropped_filters=written.dropped_filters,
                )
                verdict = await self.record(
                    written.sql,
                    written.dropped_filters,
                    await self.evaluate(with_answers(restated), written.sql, written.dropped_filters),
                )
                out["verdict"] = asdict(verdict)
                self.log("verdict", attempt=attempt, sql=written.sql, **asdict(verdict))
                if verdict.verdict == "pass":
                    break
                if verdict.verdict == "unsure":
                    return refuse(
                        f"The check could not confirm the statement: {verdict.reason}", TAG_MEANING
                    )
                if attempt == 2:
                    return refuse(
                        f"The statement failed the check twice, so it was not run: {verdict.reason}",
                        TAG_WRITER,
                    )
                out["repairs"] = 1
                written, messages = await self.write(repair_prompt(verdict), messages)
                self.log_pruned()

            # The house rules the statement follows, with the hash of the wording it followed.
            used = set(written.rules_used)
            out["rules"] = [
                {"id": r.id, "title": r.title, "sha256": r.sha256} for r in self.index.rules if r.id in used
            ]
            try:
                ran = await tools.proxy_post(
                    "run",
                    {
                        "sql": written.sql,
                        "dropped_filters": written.dropped_filters,
                        "question": with_answers(restated),
                        **stamp,
                    },
                    timeout=2 * settings.sql_proxy_timeout_s,
                )
            except tools.ProxyError as exc:
                raise Unavailable(str(exc)) from exc
            self.log("run", **{k: ran.get(k) for k in ("status", "row_count", "error", "lane")})
            if ran["status"] == "ok":
                out.update(
                    status="answered", row_count=ran["row_count"], lane=ran.get("lane", "short")
                )
            elif ran["status"] == "queued":
                out.update(status="queued", lane="long", job_id=ran.get("job_id", ""))
            else:
                return refuse(
                    f"The statement was not run: {ran.get('error') or ran['status']}", TAG_DATA
                )
            return out
        except Unavailable as exc:
            logger.warning("the proxy did not answer: %s", exc)
            return refuse(NOT_AVAILABLE, TAG_DATA)
        except tools.Stop as stop:
            # A tool ended the run: a code list with no value for the words, or a second question.
            return refuse(f"{stop} Nothing was run.", stop.tag)
        except UsageLimitExceeded:
            return refuse("The question needed too many steps. Nothing was run.", TAG_WRITER)
        except Exception:
            # A model error, a timeout, a bad output: no path may return unverified SQL.
            logger.warning("the SQL pipeline failed; refusing", exc_info=True)
            return refuse(MODEL_FAILED, TAG_WRITER)

    async def evaluate_only(self, question: str, sql: str, dropped: list[str]) -> dict[str, Any]:
        """The evaluator alone, for the checks on the evaluation. Nothing is run."""
        try:
            self.index = await tools.load_index()
            verdict = await self.evaluate(question, sql, dropped)
        except (Unavailable, tools.ProxyError):
            verdict = Verdict("unsure", NOT_AVAILABLE, [])
        except Exception:
            logger.warning("the evaluator failed", exc_info=True)
            verdict = Verdict("unsure", MODEL_FAILED, [])
        self.log("verdict", attempt=1, sql=sql, **asdict(verdict))
        return {"status": "evaluated", "verdict": asdict(verdict)}


def parse_task(task: str) -> dict[str, Any]:
    """A task is a plain question, or a JSON object: ``{"question", "history", "mode", "sql", ...}``."""
    text = task.strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if isinstance(data, dict) and isinstance(data.get("question"), str):
            return data
    return {"question": text}


async def run_question(
    task: str,
    *,
    agent: Agent[AgentDeps, Any],
    deps: AgentDeps,
    events_jsonl: Path | None = None,
    max_requests: int | None = None,
    messages: list[ModelMessage] | None = None,
) -> str:
    """Run one task through the pipeline and return its result as JSON text."""
    data = parse_task(task)
    pipeline = Pipeline(
        agent, deps, events_jsonl=events_jsonl, max_requests=max_requests, messages=messages
    )
    if data.get("mode") == "evaluate":
        result = await pipeline.evaluate_only(
            data["question"],
            str(data.get("sql", "")),
            [str(d) for d in data.get("dropped_filters") or []],
        )
    else:
        history = [str(h) for h in data.get("history") or [] if str(h).strip()]
        result = await pipeline.answer(data["question"], history)
    result["model"] = settings.active_model if hasattr(settings, "active_model") else ""
    return json.dumps(result, ensure_ascii=False)
