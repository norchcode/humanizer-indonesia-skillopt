"""Load humanizer training items for SkillOpt.

One item per line in a JSONL file:

    {"id": "p001",
     "source": "<AI-style draft to edit>",
     "reference": "<your own version, optional>",
     "preset": "akademik",
     "task_type": "akademik",
     "voice": "<optional short note on the author's voice>"}

``split_mode: ratio`` splits one file deterministically. ``split_mode:
split_dir`` reads ``train/``, ``val/`` and ``test/`` subfolders that each hold
one ``.json`` (array) or ``.jsonl`` file.
"""
from __future__ import annotations

import json
from pathlib import Path

from skillopt.datasets.base import SplitDataLoader

VALID_PRESETS = {"akademik", "ajar", "semiformal"}


def normalize_item(raw: dict, default_preset: str = "akademik") -> dict:
    item_id = str(raw.get("id") or raw.get("uid") or "").strip()
    source = str(raw.get("source") or "").strip()
    if not item_id:
        raise ValueError(f"item without id: {str(raw)[:80]}")
    if not source:
        raise ValueError(f"item {item_id} has an empty source")
    preset = str(raw.get("preset") or default_preset).strip().lower()
    if preset not in VALID_PRESETS:
        raise ValueError(f"item {item_id}: unknown preset {preset!r}")
    return {
        "id": item_id,
        "source": source,
        "reference": str(raw.get("reference") or "").strip(),
        "preset": preset,
        "task_type": str(raw.get("task_type") or preset),
        "voice": str(raw.get("voice") or "").strip(),
    }


def read_items(path: str | Path, default_preset: str = "akademik") -> list[dict]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        rows = json.loads(text)
        if not isinstance(rows, list):
            raise ValueError(f"expected a JSON array in {path}")
    items = [normalize_item(r, default_preset) for r in rows]
    seen: set[str] = set()
    for it in items:
        if it["id"] in seen:
            raise ValueError(f"duplicate id {it['id']} in {path}")
        seen.add(it["id"])
    return items


class HumanizerLoader(SplitDataLoader):
    def __init__(self, default_preset: str = "akademik", **kwargs) -> None:
        super().__init__(**kwargs)
        self.default_preset = default_preset

    def load_raw_items(self, data_path: str) -> list[dict]:
        p = Path(data_path)
        if p.is_dir():
            files = sorted(p.glob("*.jsonl")) + sorted(p.glob("*.json"))
            if len(files) != 1:
                raise ValueError(f"expected exactly one .json/.jsonl file in {p}, found {len(files)}")
            p = files[0]
        return read_items(p, self.default_preset)

    def load_split_items(self, split_path: str) -> list[dict]:
        p = Path(split_path)
        files = sorted(p.glob("*.json")) + sorted(p.glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"no .json or .jsonl file in {p}")
        return read_items(files[0], self.default_preset)
