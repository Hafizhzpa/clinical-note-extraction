"""Extract structured data from German clinical notes with Claude.

Usage: python extract.py [--model claude-opus-5-6]
Writes results/<model>.json.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Literal

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

ROOT = Path(__file__).parent
MAX_ATTEMPTS = 3  # first try + 2 retries
MAX_TOKENS = 8000

# USD per 1M tokens (input, output)
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-opus-5-6": (4.00, 20.00),
}


# --- Schema ---------------------------------------------------------------

class Medication(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str
    dose: str | None
    status: Literal["active", "stopped", "prescribed", "uncertain"]


class ClinicalNote(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    symptoms: list[str]
    medications: list[Medication]
    allergies_or_warnings: list[str]
    follow_up_actions: list[str]
    uncertainty_flags: list[str]

    @model_validator(mode="after")
    def uncertain_medication_needs_a_flag(self):
        unclear = [m.name for m in self.medications if m.dose is None or m.status == "uncertain"]
        if unclear and not self.uncertainty_flags:
            raise ValueError(f"uncertainty_flags is empty, but these medications are unclear: {unclear}")
        return self


# --- Prompt ---------------------------------------------------------------

SYSTEM = """You extract structured data from German clinical notes. A doctor relies on the result, so a missing value is acceptable and an invented one is not.

General rules
- Use only what the note says. Do not add doses, dates, diagnoses or causes from medical knowledge.
- Write free text in German and stay close to the wording of the note.
- Use an empty list when the note has nothing for a field.

Fields
- symptoms: complaints and abnormal findings the patient has. Leave out negated ones ("kein Fieber") and normal findings ("o.B.").
- medications: copy the name exactly as written. Do not complete or expand a truncated or abbreviated name.
  - dose: copy the strength as written, for example "400mg". Use null if it is missing, illegible or marked with a question mark.
  - status: "active" = the patient takes it now, "stopped" = no longer taken, "prescribed" = newly prescribed in this note, "uncertain" = the note does not settle it.
  - A change that was only discussed ("besprochen") is not a confirmed prescription: use "uncertain" for the new drug.
- allergies_or_warnings: allergies, side effects and safety warnings. Keep the doubt of the note ("V.a.", "nicht gesichert").
- follow_up_actions: next steps, including their conditions.
- uncertainty_flags: everything missing, ambiguous or in need of verification by a doctor. This covers unclear names, doses and status, suspected but unconfirmed diagnoses or allergies, missing documents, and dates.
  - Dates: add a flag for every relative or incomplete date, including the dates of follow-up appointments."""


# --- Grounding guard ------------------------------------------------------

def normalize(text: str) -> str:
    """Lowercase, German decimals to dots, umlauts to ae/oe/ue, no whitespace."""
    text = text.lower().replace("ß", "ss")
    for umlaut, plain in {"ä": "ae", "ö": "oe", "ü": "ue"}.items():
        text = text.replace(umlaut, plain)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    return re.sub(r"\s+", "", text)


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", ".", text)))


def grounding_errors(result: ClinicalNote, note: str) -> list[str]:
    """Find values that do not come from the note. Plain code, no LLM."""
    errors = []
    source = normalize(note)
    for med in result.medications:
        if normalize(med.name) not in source:
            errors.append(f"medication name '{med.name}' is not in the note")
        if med.dose is not None:
            dose = normalize(med.dose)
            if dose not in source:
                errors.append(f"dose '{med.dose}' of '{med.name}' is not in the note")
            elif dose + "?" in source:
                errors.append(f"dose '{med.dose}' of '{med.name}' is marked with '?', use null")
    texts = [*result.symptoms, *result.allergies_or_warnings, *result.follow_up_actions, *result.uncertainty_flags]
    for text in texts:
        for number in sorted(numbers(text) - numbers(note)):
            errors.append(f"number {number} in '{text}' is not in the note")
    return errors


# --- Extraction -----------------------------------------------------------

def fallback() -> ClinicalNote:
    return ClinicalNote(
        symptoms=[], medications=[], allergies_or_warnings=[], follow_up_actions=[],
        uncertainty_flags=["Automatische Extraktion fehlgeschlagen: Notiz manuell pruefen"],
    )


def extract(client: anthropic.Anthropic, model: str, note: str) -> tuple[ClinicalNote, dict]:
    """Return the validated result and a log with attempts, latency, tokens and cost."""
    result, errors, history = None, [], []
    tokens_in = tokens_out = 0
    start = time.perf_counter()

    while result is None and len(history) < MAX_ATTEMPTS:
        prompt = f"<note>\n{note}\n</note>"
        if errors:
            prompt += "\n\nA previous attempt was rejected. Avoid these errors:\n- " + "\n- ".join(errors)

        # create() instead of parse(): parse() raises on invalid output and the token usage is lost.
        # The SDK already retries network errors, rate limits and overload.
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={
                "effort": "medium",
                "format": {"type": "json_schema", "schema": anthropic.transform_schema(ClinicalNote)},
            },
        )
        tokens_in += response.usage.input_tokens
        tokens_out += response.usage.output_tokens

        if response.stop_reason != "end_turn":
            errors = [f"no usable output: {response.stop_reason}"]
        else:
            text = "".join(block.text for block in response.content if block.type == "text")
            try:
                candidate = ClinicalNote.model_validate_json(text)
                errors = grounding_errors(candidate, note)
                if not errors:
                    result = candidate
            except ValidationError as exc:
                errors = [e["msg"] for e in exc.errors()]
        history.append(errors)

    price_in, price_out = PRICES[model]
    log = {
        "attempts": len(history),
        "fallback": result is None,
        "rejected": [e for e in history if e],
        "latency_s": round(time.perf_counter() - start, 2),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cost_usd": round((tokens_in * price_in + tokens_out * price_out) / 1_000_000, 6),
    }
    return result or fallback(), log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=PRICES, default="claude-haiku-5-5")
    model = parser.parse_args().model

    load_dotenv(ROOT / ".env")
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is missing. Copy .env.example to .env and add your key.")
    client = anthropic.Anthropic()
    notes = json.loads((ROOT / "data/clinical_notes.json").read_text(encoding="utf-8"))

    output = {}
    for note in notes:
        result, log = extract(client, model, note["text"])
        output[note["id"]] = {"result": result.model_dump(), "log": log}
        print(f"{note['id']}  attempts={log['attempts']}  fallback={log['fallback']}  "
              f"{log['latency_s']:.2f}s  ${log['cost_usd']:.6f}")

    path = ROOT / "results" / f"{model}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"total ${sum(o['log']['cost_usd'] for o in output.values()):.6f}  ->  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
