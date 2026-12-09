# humanizer-indonesia-skillopt

Trains the [humanizer-indonesia](https://github.com/adhiprib/humanizer-indonesia)
skill (v1.7.2) with [Microsoft SkillOpt](https://github.com/microsoft/SkillOpt).

SkillOpt treats `SKILL.md` as the thing to optimise. On each step it:

1. runs the current skill on a batch of your passages (the *target* model),
2. scores every result (see below),
3. asks an *optimizer* model to read the failures and propose a few edits to `SKILL.md`,
4. keeps the edits only if a held-out validation set scores better.

At the end it scores the original and the trained skill on a test set neither
of them saw. The trained skill is `runs/humanizer_id/best_skill.md`.

## How a passage is scored

Each training item is an AI-sounding draft (`source`). Optionally it also has
your own version of the same passage (`reference`). The model gets the skill
and the draft and must return its final text between `<revisi_akhir>` tags.

| Part | What it checks | Effect |
|---|---|---|
| Gates | numbers kept and none invented; Gambar/Tabel/Persamaan, `[n]` and author-year citations kept; same paragraph count; no em or en dash in prose; length 0.85 to 1.30 of your version; Indonesian; tags present | any failure caps the score at 0.1 |
| Style metrics | the skill's own `scripts/metrik.py` thresholds for the preset (akademik, ajar, semiformal), plus zero "bukan X, melainkan Y" frames | share of rows passed |
| Closeness | chrF++ to your own version, as gain over the draft: 0 = no closer than the draft, 1 = identical to yours | only when `reference` is given |
| Judge (off by default) | a model rates naturalness 1 to 5 | small weight |

`soft` = 0.5 closeness + 0.3 metrics + 0.2 judge (re-weighted for the parts in
use). `hard` = all gates pass, at least 75% of metric rows pass, and the
output is closer to your version than the draft was. The validation gate uses
`soft`.

The score report for each passage is saved next to the model's answer, and the
optimizer reads it, so it knows *why* a passage lost points. Your own version
is shown to the optimizer as a hidden reference, never to the target model.

Try the scorer on any file:

```bash
humanizer-score --source draft.md --output edited.md --reference mine.md --preset akademik --no-require-tags
```

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest            # offline; a fake local model server drives the whole training loop
```

### 1. Make training data

You need 30 to 60 passages of 150 to 400 words each (2 to 4 paragraphs). See
[`data/README.md`](data/README.md). Two ways:

- **Best:** pairs you already have, an AI draft and the version you edited by
  hand. Write them straight into `data/pairs.jsonl`.
- **From your own writing:** `tools/make_pairs.py` cuts your texts into
  passages and has a model rewrite each one in an "AI" style. Your original
  becomes the reference.

  ```bash
  python tools/make_pairs.py data/tulisan/*.md --preset akademik --out data/pairs.jsonl --dry-run
  python tools/make_pairs.py data/tulisan/*.md --preset akademik --out data/pairs.jsonl --model claude-sonnet-5-5
  ```

`data/` is gitignored except the README and a 3-item example, so your
writing stays on your machine unless you choose otherwise.

### 2. Check the thresholds fit you

The thresholds in `metrik.py` were calibrated on the skill author's own
corpus. Run it on a few of your own texts first:

```bash
python skill/scripts/metrik.py data/tulisan/bab2.md --preset akademik
```

If your own writing fails a row, loosen that row in `configs/humanizer_id.yaml`
under `metric_overrides` (for example `{akademik: {rerata: [12, 22]}}`).
Otherwise the training pushes the skill away from your style.

### 3. Baseline, then train

```bash
# score the original skill on the test split
humanizer-eval --config configs/humanizer_id.yaml --skill skill/SKILL.md --split test --out_root runs/eval-seed

# smoke run: 6 passages, 1 epoch
humanizer-train --config configs/humanizer_id.yaml --limit 6 --num_epochs 1 --out_root runs/smoke

# real run
humanizer-train --config configs/humanizer_id.yaml
```

### 4. Review before you use it

```bash
diff skill/SKILL.md runs/humanizer_id/best_skill.md
```

Read the edits. Then read a handful of `runs/humanizer_id/test_eval/predictions/*/revisi.md`
next to your own versions. A higher score on a few dozen passages is a hint,
not proof. If you keep the new skill, zip it with `references/` and `scripts/`
and upload it to claude.ai as before.

## Model backends

`configs/humanizer_id.yaml` uses `backend: claude`: both roles run through the
`claude` CLI on your machine (`claude -p`), on your own Claude login. Change
`model.optimizer` and `model.target` there.

Things to know about the `claude` backend:

- The skill is appended to Claude Code's own system prompt, so the target
  behaves a little differently from claude.ai.
- By default SkillOpt loads your user and project settings. To keep your
  personal `CLAUDE.md` and installed skills (including the original
  humanizer-indonesia) out of the rollouts, run with
  `CLAUDE_SETTING_SOURCES=project`. Whether this also hides user-level skills
  is not verified yet, so check one rollout's answer first.

Any OpenAI-compatible endpoint also works:

```bash
export OPENAI_COMPATIBLE_API_KEY=...   # never commit this
humanizer-train --config configs/humanizer_id.yaml --backend openai_compatible \
  --openai_compatible_base_url https://example.com/v1 --openai_compatible_model some-model
```

See SkillOpt's README for Azure OpenAI, Qwen, MiniMax and the others.

## Cost

Every rollout sends the whole skill (about 20k tokens) plus the appendix
`id-ai-tells.md` (about 7k tokens). With 40 passages and the shipped config
(split 5:2:3, batch 8, 2 epochs), a run is roughly 140 target calls and 25
optimizer calls: about 5 to 6 million input tokens. Prompt caching cuts the
real cost, since the system prompt repeats. Do the smoke run first.

## Layout

```
skill/                  seed copy of humanizer-indonesia 1.7.2 (see skill/SOURCE.md)
humanizer_skillopt/
  scorer.py             gates, metrik.py rows, chrF++ closeness
  adapter.py            SkillOpt EnvAdapter: prompts, rollout, conversation.json
  dataloader.py         JSONL items, ratio or split_dir splits
  prompts.py            target, judge and pair-maker prompts
  train.py, eval.py     SkillOpt's CLIs with the humanizer_id env registered
configs/humanizer_id.yaml
configs/_base_/default.yaml   copied from SkillOpt (needed for _base_ inheritance)
tools/make_pairs.py
data/                   your data (gitignored) + example.jsonl
tests/                  offline tests, including a full fake-model training loop
```

## Licenses

MIT. The seed skill in `skill/` is by Pribadi Mumpuni Adhi (MIT, see
`skill/LICENSE`). `configs/_base_/default.yaml` comes from Microsoft SkillOpt
(MIT). SkillOpt is installed as a dependency, pinned to commit `1729976`.
