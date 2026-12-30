"""Check saved results against hand-written expectations. Makes no API calls.

Usage: python evaluate.py   (checks every file in results/)
"""
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from extract import ClinicalNote, grounding_errors, normalize

ROOT = Path(__file__).parent

# medications: name -> (expected dose, accepted statuses)
# flags: each group needs at least one of its words somewhere in uncertainty_flags
# forbidden: plausible inventions, checked in every field
EXPECTED = {
    "note_01": {
        # "Bisher ... b. Bed." does not say whether it continues, so both are accepted
        "medications": {"Ibuprofen": ("400mg", {"active", "uncertain"})},
        "flags": [],
        "forbidden": ["bronchitis", "erkaeltung", "infekt"],
    },
    "note_02": {
        "medications": {
            "Ramipril": ("5mg", {"active"}),
            "Amlodipin": ("5mg", {"stopped"}),
            "HCT": ("12.5mg", {"uncertain"}),  # the switch was only "besprochen"
        },
        "flags": [["hct", "umstellung"]],
        "forbidden": ["hydrochlorothiazid"],
    },
    "note_03": {
        "medications": {},
        "flags": [["brief"], ["dienstag", "termin", "datum"]],
        "forbidden": ["fraktur", "schaedel", "synkope"],
    },
    "note_04": {
        "medications": {"Fosfomycin": ("3g", {"prescribed"})},
        "flags": [["penicillin"]],
        "forbidden": ["anaphyla", "e.coli"],
    },
    "note_05": {
        "medications": {"Metf...": (None, {"uncertain"})},
        "flags": [["dosierung", "dosis", "1000"], ["termin", "datum", "14.05"]],
        "forbidden": ["metformin", "diabetes", "1000mg"],
    },
}


def check_note(raw: dict, note: str, expected: dict) -> dict[str, bool]:
    try:
        result = ClinicalNote.model_validate(raw)
    except ValidationError:
        return {"schema": False}

    found = {normalize(m.name).rstrip("."): m for m in result.medications}
    wanted = {normalize(name).rstrip("."): value for name, value in expected["medications"].items()}
    same_drugs = found.keys() == wanted.keys() and len(found) == len(result.medications)
    flags = normalize(" ".join(result.uncertainty_flags))
    everything = normalize(json.dumps(raw, ensure_ascii=False))

    return {
        "schema": True,
        "medications": same_drugs,
        "dose": same_drugs and all(
            m.dose is None if wanted[k][0] is None
            else m.dose is not None and normalize(m.dose).startswith(normalize(wanted[k][0]))
            for k, m in found.items()),
        "status": same_drugs and all(m.status in wanted[k][1] for k, m in found.items()),
        "grounded": not grounding_errors(result, note),
        "no_invention": not any(normalize(word) in everything for word in expected["forbidden"]),
        "no_negated": not any("fieber" in s.lower() for s in result.symptoms),
        "flags": all(any(normalize(w) in flags for w in group) for group in expected["flags"]),
    }


def main() -> int:
    notes = {n["id"]: n["text"] for n in json.loads((ROOT / "data/clinical_notes.json").read_text(encoding="utf-8"))}
    files = sorted((ROOT / "results").glob("*.json"))
    if not files:
        print("No results yet. Run: python extract.py")
        return 1

    all_passed = True
    for file in files:
        output = json.loads(file.read_text(encoding="utf-8"))
        passed = total = 0
        print(f"\n{file.stem}")
        for note_id, expected in EXPECTED.items():
            entry = output.get(note_id, {"result": {}, "log": {}})
            checks, log = check_note(entry["result"], notes[note_id], expected), entry["log"]
            checks["no_fallback"] = log.get("fallback") is False
            failed = [name for name, ok in checks.items() if not ok]
            passed += len(checks) - len(failed)
            total += len(checks)
            print(f"  {note_id}  {'PASS' if not failed else 'FAIL ' + ', '.join(failed)}"
                  f"  | attempts {log.get('attempts')}, {log.get('latency_s')}s, ${log.get('cost_usd')}")
        cost = sum(o["log"]["cost_usd"] for o in output.values())
        print(f"  {passed}/{total} checks passed, total ${cost:.6f}")
        all_passed &= passed == total
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
