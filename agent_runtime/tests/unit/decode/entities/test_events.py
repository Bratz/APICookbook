"""Unit tests for the event union (``decode.entities.events``): unique ``kind`` literals, frozen."""

import dataclasses

import pytest

from decode.entities import events

ALL_EVENT_TYPES = [events.AskUserRequested, events.TaskListUpdated]


def test_every_event_kind_discriminant_is_unique():
    samples = [events.AskUserRequested(tool_call_id="t", question="?"), events.TaskListUpdated()]
    kinds = [e.kind for e in samples]

    assert len(kinds) == len(set(kinds))
    assert len(samples) == len(ALL_EVENT_TYPES)


@pytest.mark.parametrize("event_type", ALL_EVENT_TYPES)
def test_events_are_frozen_dataclasses(event_type):
    assert dataclasses.is_dataclass(event_type)
    assert event_type.__dataclass_params__.frozen is True


def test_task_list_updated_defaults_to_empty_tuple():
    assert events.TaskListUpdated().tasks == ()
