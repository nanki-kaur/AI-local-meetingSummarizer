import json

import pytest
from pydantic import ValidationError

from src.nlp.schemas import validate_meeting_summary


@pytest.fixture
def valid_summary():
    """Provide a valid meeting summary for testing."""

    return {
        "executive_summary": "Project delivery discussion",
        "key_points": ["Backend development completed"],
        "decisions": ["Release approved"],
        "action_items": [
            {
                "task": "Deploy application",
                "owner": "Nanki",
                "deadline": "Friday",
                "priority": "High"
            }
        ]
    }


def test_valid_summary(valid_summary):
    result = validate_meeting_summary(json.dumps(valid_summary))

    assert result.executive_summary == "Project delivery discussion"
    assert result.action_items[0].owner == "Nanki"


def test_invalid_priority(valid_summary):
    valid_summary["action_items"][0]["priority"] = "Urgent"

    with pytest.raises(ValidationError):
        validate_meeting_summary(json.dumps(valid_summary))


def test_missing_summary(valid_summary):
    del valid_summary["executive_summary"]

    with pytest.raises(ValidationError):
        validate_meeting_summary(json.dumps(valid_summary))


def test_malformed_json():
    with pytest.raises(ValidationError):
        validate_meeting_summary("invalid json")


def test_nullable_fields(valid_summary):
    item = valid_summary["action_items"][0]

    item["owner"] = None
    item["deadline"] = None
    item["priority"] = None

    result = validate_meeting_summary(json.dumps(valid_summary))

    assert result.action_items[0].owner is None
    assert result.action_items[0].deadline is None
    assert result.action_items[0].priority is None


def test_empty_task(valid_summary):
    valid_summary["action_items"][0]["task"] = "   "

    with pytest.raises(ValidationError):
        validate_meeting_summary(json.dumps(valid_summary))


def test_unexpected_fields(valid_summary):
    valid_summary["unexpected_field"] = "Unauthorized data"

    with pytest.raises(ValidationError):
        validate_meeting_summary(json.dumps(valid_summary))


def test_incorrect_data_type(valid_summary):
    valid_summary["key_points"] = 123

    with pytest.raises(ValidationError):
        validate_meeting_summary(json.dumps(valid_summary))


def test_empty_action_items(valid_summary):
    valid_summary["action_items"] = []

    result = validate_meeting_summary(json.dumps(valid_summary))

    assert result.action_items == []


def test_empty_executive_summary(valid_summary):
    valid_summary["executive_summary"] = ""

    with pytest.raises(ValidationError):
        validate_meeting_summary(json.dumps(valid_summary))