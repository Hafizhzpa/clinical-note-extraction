# Clinical note extraction

Turns 5 synthetic German clinical notes into strict JSON with Claude. Values that are missing or unclear are flagged, never guessed.

## Run

```
pip install -r requirements.txt
python extract.py && python evaluate.py
```

`extract.py` needs an Anthropic API key: copy `.env.example` to `.env` and fill it in. `evaluate.py` and `python -m pytest` work without a key.

Compare another model: `python extract.py --model claude-opus-5-6`

## How it works

1. **Schema:** Claude answers in a fixed JSON schema and Pydantic validates it again. A medication without a dose or with status `uncertain` must come with an uncertainty flag.
2. **Grounding guard:** plain code checks that each medication name, dose and number appears in the note. A dose followed by `?` must be `null`.
3. **Retry:** a rejected answer is retried up to 2 times with the errors in the prompt.
4. **Fallback:** if all attempts fail, the note returns empty lists and one flag asking for manual review.
5. **Log:** attempts, rejected errors, latency, tokens and estimated cost per note are saved in `results/`.

## Evaluation

`evaluate.py` compares the results with expectations written by hand: schema, medication names, doses, status, grounding, known inventions (such as completing `Metf...` to Metformin), negated symptoms, required flags and use of the fallback.

One expectation was relaxed after the first runs: Ibuprofen in `note_01` may be `active` or `uncertain`. "Bisher ... b. Bed." does not say whether it continues, and the first version accepted only `active`.

Limits: 5 notes are too few to measure accuracy, and the guard checks names, doses and numbers only, not the meaning of free text. In 1 of 10 repeated Haiku runs, a flag for `note_05` said "Metformin": the evaluation caught it, the guard did not.

## Decision log

1. **Built first:** the schema and a plain-code guard that checks names, doses and numbers against the note, because an invented dose is the worst error here.
2. **Biggest tradeoff:** if all attempts fail, the whole note goes to manual review. This is safe, but it also drops the parts that were correct.
3. **Where AI helped:** Claude Code wrote most of the code and tests. I reviewed the clinical judgement calls, such as keeping HCT `uncertain` because the switch was only "besprochen".
4. **Where AI fell short:** one run passed 45/45, but repeated runs showed Haiku missing the undated follow-up in `note_03` in 4 of 20 cases. After a clearer date rule it was 0 of 30.
5. **Model choice:** Haiku 5.5 is the default. It passed the same checks as Opus 5.6 at about 1/30 of the cost, but only Haiku was tested repeatedly.
6. **With another day:** check the meaning of free text, not only its numbers, and add more notes reviewed by a doctor.
