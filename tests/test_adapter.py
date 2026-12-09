"""Offline adapter tests. The target model is a fake that returns the author's
version (or the source when there is none), so no model is ever called."""
import json
import re
from pathlib import Path

from humanizer_skillopt import ENV_NAME
from humanizer_skillopt.adapter import HumanizerAdapter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "example.jsonl"
ITEMS = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
BY_SOURCE = {it["source"]: it.get("reference") or it["source"] for it in ITEMS}


def fake_chat(system: str, user: str) -> str:
    assert "humanizer" in system.lower() or "Humanizer" in system
    assert "# Lampiran rujukan" in system
    src = re.search(r"<teks_asli>\n(.*)\n</teks_asli>", user, re.S).group(1)
    return f"Audit: beres.\n<revisi_akhir>\n{BY_SOURCE[src]}\n</revisi_akhir>"


def make_adapter(tmp_path) -> HumanizerAdapter:
    ad = HumanizerAdapter(data_path=str(DATA), split_ratio="1:1:1", workers=2,
                          split_output_dir=str(tmp_path / "splits"))
    ad.setup({"out_root": str(tmp_path), "env": ENV_NAME})
    ad.chat_fn = fake_chat
    return ad


def test_split_and_task_types(tmp_path):
    ad = make_adapter(tmp_path)
    n = len(ad.dataloader.train_items) + len(ad.dataloader.val_items) + len(ad.dataloader.test_items)
    assert n == 3
    assert set(ad.get_task_types()) <= {"akademik", "ajar", "semiformal"}


def test_rollout_writes_reflection_inputs(tmp_path):
    ad = make_adapter(tmp_path)
    skill = (ROOT / "skill" / "SKILL.md").read_text(encoding="utf-8")
    out = tmp_path / "rollout"
    results = ad.rollout(ITEMS, skill, str(out))
    assert [r["id"] for r in results] == [it["id"] for it in ITEMS]
    for r, it in zip(results, ITEMS):
        assert 0.0 <= r["soft"] <= 1.0 and r["hard"] in (0, 1)
        assert r["n_turns"] == 1
        conv = json.loads((out / "predictions" / it["id"] / "conversation.json").read_text(encoding="utf-8"))
        assert [m["role"] for m in conv] == ["user", "assistant", "system"]
        assert conv[2]["content"].startswith("Scorer report")
        if it.get("reference"):
            assert r["reference_text"].endswith(it["reference"])
            assert r["similarity_gain"] == 1.0
        else:
            assert r["reference_text"] == ""


def test_model_error_scores_zero(tmp_path):
    ad = make_adapter(tmp_path)

    def boom(system, user):
        raise TimeoutError("no answer")

    ad.chat_fn = boom
    [r] = ad.rollout(ITEMS[:1], "skill", str(tmp_path / "err"))
    assert r["hard"] == 0 and r["soft"] <= 0.1
    assert r["fail_reason"].startswith("model call failed: TimeoutError")


def test_registered_in_skillopt_cli():
    from scripts import eval_only, train

    from humanizer_skillopt._register import patch

    for mod in (train, eval_only):
        patch(mod)
        patch(mod)  # idempotent
        adapter = mod.get_adapter({"env": ENV_NAME, "data_path": str(DATA), "workers": 3})
        assert isinstance(adapter, HumanizerAdapter)
        assert adapter.workers == 3
