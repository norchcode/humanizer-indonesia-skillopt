import json
from pathlib import Path

import pytest

from humanizer_skillopt import scorer
from humanizer_skillopt.scorer import ScoreConfig, chrf, extract_revision, numbers, references, score

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = [json.loads(l) for l in (ROOT / "data" / "example.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def wrap(text: str) -> str:
    return f"Catatan audit singkat.\n\n<revisi_akhir>\n{text}\n</revisi_akhir>"


def test_metrik_loads_presets():
    mod = scorer.load_metrik()
    assert set(mod.PRESET) == {"akademik", "ajar", "semiformal"}


def test_extract_revision_prefers_last_block_and_falls_back():
    text, found = extract_revision("x <revisi_akhir>satu</revisi_akhir> y <revisi_akhir>dua</revisi_akhir>")
    assert (text, found) == ("dua", True)
    text, found = extract_revision("tanpa tag")
    assert (text, found) == ("tanpa tag", False)


def test_numbers_normalise_latex_decimal():
    assert numbers("nilai $0{,}5$ dan 1.234 serta 0,5") == {"0,5", "1.234"}


def test_references_are_normalised():
    refs = references("Lihat Tabel 2 dan Pers. 3. Menurut Santoso (2021) dan (Wibowo dkk., 2020) serta [3, 4].")
    assert {"tabel 2", "persamaan 3", "santoso 2021", "wibowo 2020", "[3,4]"} <= refs


def test_chrf_bounds():
    assert chrf("sama persis", "sama persis") == pytest.approx(1.0)
    assert chrf("abc", "xyz") == 0.0


def test_reference_as_output_beats_unchanged_source():
    item = EXAMPLES[0]
    good = score(item["source"], wrap(item["reference"]), item["reference"], ScoreConfig(preset="akademik"))
    lazy = score(item["source"], wrap(item["source"]), item["reference"], ScoreConfig(preset="akademik"))
    assert all(g["ok"] for g in good.gates.values()), good.report
    assert good.similarity["score"] == pytest.approx(1.0)
    assert lazy.similarity["gain"] == pytest.approx(0.0)
    assert lazy.hard == 0
    assert good.soft > lazy.soft


def test_lost_number_caps_score():
    item = EXAMPLES[0]
    broken = item["reference"].replace("42 petak", "empat puluh petak")
    s = score(item["source"], wrap(broken), item["reference"], ScoreConfig())
    assert not s.gates["numbers_kept"]["ok"]
    assert s.soft <= 0.1 and s.hard == 0
    assert "numbers_kept" in scorer.failure_summary(s)


def test_invented_number_fails():
    item = EXAMPLES[0]
    s = score(item["source"], wrap(item["reference"] + " Angka ini naik 7 persen."), item["reference"], ScoreConfig())
    assert not s.gates["no_new_numbers"]["ok"]


def test_small_number_words_and_digits_are_interchangeable():
    src = "Ada tiga desa dan 2 sungai yang diamati dalam penelitian ini oleh tim kami."
    out = "Tim kami mengamati 3 desa dan dua sungai dalam penelitian ini."
    s = score(src, wrap(out), None, ScoreConfig(min_len_ratio=0.5))
    assert s.gates["numbers_kept"]["ok"] and s.gates["no_new_numbers"]["ok"]


def test_dash_gate_allows_numeric_ranges_only():
    base = "Debit diukur pada pekan 10–20 di semua petak yang ada di desa itu dan hasilnya dicatat."
    assert score(base, wrap(base), None).gates["no_prose_dash"]["ok"]
    bad = base.replace("dan hasilnya", "— dan hasilnya")
    assert not score(base, wrap(bad), None).gates["no_prose_dash"]["ok"]


def test_paragraph_and_format_gates():
    item = EXAMPLES[1]
    merged = item["reference"].replace("\n\n", " ")
    s = score(item["source"], wrap(merged), item["reference"], ScoreConfig(preset="semiformal"))
    assert not s.gates["paragraphs_kept"]["ok"]
    s = score(item["source"], item["reference"], item["reference"], ScoreConfig(preset="semiformal"))
    assert not s.gates["format"]["ok"]


def test_no_reference_uses_metrics_only():
    item = EXAMPLES[2]
    s = score(item["source"], wrap(item["source"]), None, ScoreConfig(preset="ajar"))
    assert s.similarity is None
    assert s.soft == pytest.approx(s.metrics_score, abs=1e-3)


def test_judge_is_blended():
    item = EXAMPLES[0]
    cfg = ScoreConfig(preset="akademik")
    without = score(item["source"], wrap(item["reference"]), item["reference"], cfg)
    with_low = score(item["source"], wrap(item["reference"]), item["reference"], cfg, judge=0.0)
    assert with_low.soft < without.soft


def test_cli_runs(tmp_path, capsys):
    item = EXAMPLES[0]
    (tmp_path / "src.md").write_text(item["source"], encoding="utf-8")
    (tmp_path / "out.md").write_text(item["reference"], encoding="utf-8")
    (tmp_path / "ref.md").write_text(item["reference"], encoding="utf-8")
    rc = scorer.main(["--source", str(tmp_path / "src.md"), "--output", str(tmp_path / "out.md"),
                      "--reference", str(tmp_path / "ref.md"), "--no-require-tags"])
    assert rc == 0
    assert "Scorer report" in capsys.readouterr().out
