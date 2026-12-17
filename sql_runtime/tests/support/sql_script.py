"""A scripted model that plays the SQL agents, for tests. No real model is called.

It knows which agent it is from the instructions it gets, as a real model does.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall

QUESTION = "List the dormant accounts: show the institution and the account number."
DORMANT = "SELECT a.INST_ID, a.ACCT_NO FROM ACCT_MASTER_V a WHERE a.ACCT_STATUS_VAL <> 'C' AND a.ACCT_STATUS_VAL = 'D' LIMIT 1000"
ACTIVE = DORMANT.replace(
    "= 'D'", "= 'A'"
)  # a wrong code value: only the back-translation can see it
NO_FILTER = (
    "SELECT a.INST_ID, a.ACCT_NO FROM ACCT_MASTER_V a WHERE a.ACCT_STATUS_VAL = 'D' LIMIT 1000"
)
BAD_CODE = DORMANT.replace("= 'D'", "= 'ZZ'")


def answer(sql: str = "", **fields: Any) -> dict[str, Any]:
    return {
        "answerable": bool(sql),
        "sql": sql,
        "views_used": ["ACCT_MASTER_V"] if sql else [],
        **fields,
    }


class Script:
    """What each agent says, in order. ``writer`` items are tool calls ``(tool, args)`` or answers."""

    def __init__(self, writer: list[Any], judgements: list[dict[str, str]] | None = None) -> None:
        self.writer = list(writer)
        self.judgements = list(judgements or [])
        self.prompts: dict[str, list[str]] = {
            "writer": [],
            "describe": [],
            "compare": [],
            "question": [],
            "intent": [],
            "prune": [],
            "metric": [],
        }
        self.instructions: list[str] = []
        self.metric_plan: dict[str, Any] = {"use": False}  # what the metric agent answers to PLAN
        self.metric_pick: dict[str, Any] | None = None  # what it answers to PICK; None: the first listed view, if the plan says use
        self.families: list[str] | None = (
            None  # what the intent agent answers; None = every family listed
        )
        self.columns: list[str] = []  # what the column prune agent answers
        self.enhanced: str | None = (
            None  # what the enhancer answers for a question that is no follow-up
        )

    async def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
        text = "\n".join(
            str(part.content)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, (UserPromptPart, ToolReturnPart))
        )
        instructions = info.instructions or ""
        last = messages[-1].parts[-1]
        # A prompt can be a list of texts with a cache point between them.
        prompt = "\n".join(p for p in last.content if isinstance(p, str)) if isinstance(getattr(last, "content", None), list) else str(last.content) if isinstance(last, (UserPromptPart, ToolReturnPart)) else ""
        if "You write ONE PostgreSQL SELECT" in instructions:
            self.prompts["writer"].append(text)
            self.instructions.append(instructions)
            step = self.writer.pop(0)
            if isinstance(step, tuple):
                yield {0: DeltaToolCall(name=step[0], json_args=json.dumps(step[1]))}
            elif isinstance(step, Exception):
                raise step
            else:
                yield {
                    0: DeltaToolCall(
                        name=info.output_tools[0].name,
                        json_args=json.dumps(_output_args(info, step)),
                    )
                }
        elif "Rewrite it as ONE complete question" in instructions:
            self.prompts["question"].append(prompt)
            if "New message:\n" in prompt:
                yield "How many dormant accounts are there in each institution?"
            else:  # a complete question comes back as it is, unless the test says otherwise
                yield self.enhanced or prompt.split("Question:\n", 1)[1]
        elif "Pick the families whose views" in instructions:
            self.prompts["intent"].append(prompt)
            listed = [
                line[2:].split(":", 1)[0] for line in prompt.splitlines() if line.startswith("- ")
            ]
            families = listed if self.families is None else self.families
            yield {
                0: DeltaToolCall(
                    name=info.output_tools[0].name, json_args=json.dumps({"families": families})
                )
            }
        elif "You get the metrics of a bank's data model" in instructions:
            self.prompts["metric"].append(prompt)
            if isinstance(self.metric_plan, Exception):
                raise self.metric_plan
            if "Task PICK" in prompt:  # the first call: the view of the first listed metric, unless a test says otherwise
                listed = [line[3:].split(":", 1)[0] for line in prompt.splitlines() if line.startswith("## ")]
                pick = self.metric_pick or {"use": bool(self.metric_plan.get("use")), "view": listed[0]}
                yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args=json.dumps(pick))}
                return
            yield {
                0: DeltaToolCall(
                    name=info.output_tools[0].name, json_args=json.dumps(self.metric_plan)
                )
            }
        elif "Pick the columns that a query for this question" in instructions:
            self.prompts["prune"].append(prompt)
            yield {
                0: DeltaToolCall(
                    name=info.output_tools[0].name, json_args=json.dumps({"columns": self.columns})
                )
            }
        elif prompt.startswith("Task DESCRIBE"):
            self.prompts["describe"].append(prompt)
            yield "One row for each dormant account that is not closed: the institution and the account number."
        else:
            assert prompt.startswith("Task COMPARE"), prompt[:80]
            self.prompts["compare"].append(prompt)
            yield {
                0: DeltaToolCall(
                    name=info.output_tools[0].name, json_args=json.dumps(self.judgements.pop(0))
                )
            }


def _output_args(info: AgentInfo, value: dict[str, Any]) -> dict[str, Any]:
    """The output tool's arguments: flat, or under one name, as the schema says."""
    properties = info.output_tools[0].parameters_json_schema.get("properties", {})
    return value if "answerable" in properties else {next(iter(properties)): value}


PASS = {
    "back_translation": "pass",
    "view_choice": "pass",
    "reason": "It is what the question asks.",
}
FAIL = {
    "back_translation": "fail",
    "view_choice": "pass",
    "reason": "It lists active accounts, not dormant ones.",
}
UNSURE = {
    "back_translation": "unsure",
    "view_choice": "pass",
    "reason": "The question has two readings.",
}
SEMANTICS = ("get_view_semantics", {"views": ["ACCT_MASTER_V"]})
CODES = (
    "lookup_codes",
    {"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL", "search": "dormant"},
)
