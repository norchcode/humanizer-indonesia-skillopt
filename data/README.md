# Training data

Everything in this folder except this README and `example.jsonl` is
gitignored. Your writing stays local unless you change `.gitignore`.

## Format

`pairs.jsonl`, one passage per line:

```json
{"id": "bab2-001", "source": "AI-style draft", "reference": "your own version", "preset": "akademik"}
```

| Field | Required | Notes |
|---|---|---|
| `id` | yes | unique |
| `source` | yes | the draft the skill must edit. Paragraphs separated by a blank line (`\n\n`) |
| `reference` | no, but strongly recommended | your own version of the same passage. Without it, only the gates and style metrics score the result |
| `preset` | no (default `akademik`) | `akademik`, `ajar` or `semiformal` |
| `task_type` | no (defaults to preset) | used for stratified sampling |
| `voice` | no | a short note about your voice, passed to the model |

See `example.jsonl` for three made-up passages.

## What makes good data

- **30 to 60 passages.** Fewer and the validation gate is mostly noise.
- **150 to 400 words, 2 to 4 paragraphs each.** Sentence-length metrics are
  meaningless on one short paragraph.
- **Your real writing as `reference`.** The closeness score pulls the skill
  toward it. Text you would not sign gives the wrong target.
- **Real AI drafts as `source` if you have them** (a draft from ChatGPT or
  Gemini and the version you fixed by hand). `tools/make_pairs.py` makes
  synthetic drafts, which only show the AI habits listed in
  `id-ai-tells.md`.
- **Same numbers, citations and paragraph count in both versions.** The gates
  check them against `source`, so a pair that already disagrees can never
  pass. `make_pairs.py` drops such pairs for you.
- **Mix of presets** only if you write in more than one register.
- **No confidential text**, such as unpublished manuscripts you are not
  allowed to share. The model calls send it to the model provider.

## Splits

`split_mode: ratio` (default) splits `pairs.jsonl` 5:2:3 into train,
validation and test with a fixed seed, under `runs/.../_generated_splits/`.
To fix the test set yourself, make `train/`, `val/` and `test/` folders here,
each with one `.jsonl` file, and set `split_mode: split_dir` and
`split_dir: data` in the config.
