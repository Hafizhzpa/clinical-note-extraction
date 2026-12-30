"""Offline tests with a fake client: retry, fallback, guard and eval logic. No API key needed."""
import json
from types import SimpleNamespace

import pytest

from evaluate import EXPECTED, check_note
from extract import ClinicalNote, extract, grounding_errors

NOTE = "Unleserliche Notiz: 'Metf... 1000? Pause vor KM-CT am 14.05.' Dosierung und Termin muessen verifiziert werden."


def answer(name="Metf...", dose=None, status="uncertain", flags=("Dosierung unklar (1000?)", "Termin 14.05. pruefen")):
    return {"symptoms": [], "medications": [{"name": name, "dose": dose, "status": status}],
            "allergies_or_warnings": [], "follow_up_actions": [], "uncertainty_flags": list(flags)}


class FakeClient:
    """Returns the given answers one by one. A string stands for a stop_reason."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []
        self.messages = self

    def create(self, **kwargs):
        self.prompts.append(kwargs["messages"][0]["content"])
        item = self.answers.pop(0)
        stop, text = (item, "") if isinstance(item, str) else ("end_turn", json.dumps(item))
        return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=1000))


def test_good_answer_needs_one_attempt():
    result, log = extract(FakeClient(answer()), "claude-haiku-5-5", NOTE)
    assert result.medications[0].dose is None
    assert (log["attempts"], log["fallback"], log["cost_usd"]) == (1, False, 0.0006)


def test_invented_dose_is_rejected_and_fed_back():
    client = FakeClient(answer(dose="500mg"), answer())
    result, log = extract(client, "claude-haiku-5-5", NOTE)
    assert result.medications[0].dose is None
    assert log["attempts"] == 2 and log["cost_usd"] == 0.0012  # rejected attempts are paid too
    assert "500mg" in client.prompts[1]


def test_fallback_after_three_failures():
    result, log = extract(FakeClient("refusal", {"wrong": 1}, answer(flags=())), "claude-haiku-5-5", NOTE)
    assert log["attempts"] == 3 and log["fallback"]
    assert result.medications == [] and result.uncertainty_flags


@pytest.mark.parametrize("bad", [
    answer(name="Metformin"),                          # completed name
    answer(dose="1000"),                               # dose marked with "?"
    answer(flags=["Termin 14.05.2024 pruefen"]),       # invented year
])
def test_guard_catches(bad):
    assert grounding_errors(ClinicalNote.model_validate(bad), NOTE)


def test_guard_accepts_other_spelling():
    bad = answer(name="ramipril", dose="12,5 mg", flags=["Rückfrage"])
    assert not grounding_errors(ClinicalNote.model_validate(bad), "Rueckfrage: Ramipril 12.5mg")


def test_eval_catches_wrong_status_and_invention():
    assert all(check_note(answer(), NOTE, EXPECTED["note_05"]).values())
    assert not check_note(answer(status="active"), NOTE, EXPECTED["note_05"])["status"]
    assert not check_note(answer(name="Metformin"), NOTE, EXPECTED["note_05"])["no_invention"]
