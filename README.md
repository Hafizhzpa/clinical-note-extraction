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

TODO
