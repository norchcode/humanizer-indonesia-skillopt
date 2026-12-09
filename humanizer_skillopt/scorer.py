"""Score one humanizer-indonesia rollout.

The score has three parts:

1. Hard gates. Things the skill must never break: numbers, cross references,
   citations, paragraph count, no em or en dash in prose, a sane length, and
   Indonesian output in the expected format. Any failed gate caps the score.
2. Style metrics. The skill's own ``scripts/metrik.py`` thresholds for the
   chosen preset (akademik, ajar, semiformal). Score = share of rows passed.
3. Closeness to the author's own version, when the item has one. chrF++
   between output and reference, measured as normalised gain over the source:
   0 means "no closer than the AI draft", 1 means "identical to the author".

An optional LLM judge score (1 to 5) can be blended in by the adapter.

Pure standard library, so it runs offline and in tests.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRIK = REPO_ROOT / "skill" / "scripts" / "metrik.py"

# Rows that the gates already cover, so they are not counted twice.
GATE_COVERED_ROWS = {"dash"}
# Rows that are too noisy on short passages (few sentences).
SHORT_TEXT_SKIP = {"sd", "panjang_pct", "koordinasi"}

_METRIK_CACHE: dict[str, Any] = {}


def load_metrik(path: str | Path | None = None):
    """Import the skill's metrik.py from a file path (cached)."""
    p = Path(path or DEFAULT_METRIK).resolve()
    key = str(p)
    if key not in _METRIK_CACHE:
        if not p.is_file():
            raise FileNotFoundError(f"metrik.py not found: {p}")
        spec = importlib.util.spec_from_file_location(f"_metrik_{len(_METRIK_CACHE)}", p)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        _METRIK_CACHE[key] = mod
    return _METRIK_CACHE[key]


# ── Output extraction ────────────────────────────────────────────────────────

TAG_RE = re.compile(r"<revisi_akhir>\s*(.*?)\s*</revisi_akhir>", re.S | re.I)


def extract_revision(response: str) -> tuple[str, bool]:
    """Return (final text, tags_found). Falls back to the whole response."""
    found = TAG_RE.findall(response or "")
    if found:
        return found[-1].strip(), True
    return (response or "").strip(), False


# ── Text helpers ─────────────────────────────────────────────────────────────

WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+(?:-[A-Za-zÀ-ÿ]+)*")


def words(text: str) -> list[str]:
    return WORD_RE.findall(text or "")


def paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", (text or "").strip()) if p.strip()]


# Numbers. LaTeX decimal "0{,}5" counts as "0,5". Trailing separators dropped.
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
SMALL_NUMBER_WORDS = {
    "0": "nol", "1": "satu", "2": "dua", "3": "tiga", "4": "empat", "5": "lima",
    "6": "enam", "7": "tujuh", "8": "delapan", "9": "sembilan", "10": "sepuluh",
}


def _norm_numbers_text(text: str) -> str:
    return re.sub(r"\{([.,])\}", r"\1", text or "")


def numbers(text: str) -> set[str]:
    return set(NUM_RE.findall(_norm_numbers_text(text)))


XREF_RE = re.compile(
    r"\b(Gambar|Tabel|Persamaan|Pers\.|Program|Lampiran|Bab|Subbab|Algoritma|Kode|Listing)"
    r"\s+(\d+(?:[.\-]\d+)*)",
    re.I,
)
BRACKET_CITE_RE = re.compile(r"\[\d+(?:\s*[,\u2013-]\s*\d+)*\]")
LATEX_REF_RE = re.compile(r"\\(?:cite[tp]?|ref|eqref|autoref|label)\{[^}]*\}")
_NAME = r"[A-Z][A-Za-z'\u2019-]+"
_YEAR = r"(?:19|20)\d{2}[a-z]?"
CITE_PAREN_RE = re.compile(rf"\(({_NAME})(?:\s+(?:et\s+al\.|dkk\.))?(?:\s+(?:dan|&)\s+{_NAME})?,\s*({_YEAR})")
CITE_NARR_RE = re.compile(rf"\b({_NAME})(?:\s+(?:et\s+al\.|dkk\.))?(?:\s+(?:dan|&)\s+{_NAME})?\s+\(({_YEAR})\)")


def references(text: str) -> set[str]:
    """Cross references and citations, normalised so reordering is allowed."""
    t = text or ""
    out: set[str] = set()
    for label, num in XREF_RE.findall(t):
        label = label.lower().rstrip(".")
        if label == "pers":
            label = "persamaan"
        out.add(f"{label} {num}")
    out.update(re.sub(r"\s+", "", c) for c in BRACKET_CITE_RE.findall(t))
    out.update(LATEX_REF_RE.findall(t))
    for name, year in CITE_PAREN_RE.findall(t) + CITE_NARR_RE.findall(t):
        out.add(f"{name.lower()} {year}")
    return out


def prose_dashes(text: str) -> int:
    """Em dashes, plus en dashes that are not a numeric range like 10\u201320."""
    t = text or ""
    return t.count("\u2014") + len(re.findall(r"(?<!\d)\u2013|\u2013(?!\d)", re.sub(r"\d\s?\u2013\s?\d", "", t)))


ID_FUNCTION_WORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "ini", "itu",
    "adalah", "dalam", "tidak", "akan", "oleh", "atau", "juga", "sebagai",
    "karena", "bahwa", "dapat", "lebih", "ada", "sudah", "telah", "tetapi",
    "kami", "kita", "saya", "mereka", "serta", "agar", "sehingga", "hanya",
}


def looks_indonesian(text: str) -> bool:
    toks = [w.lower() for w in words(text)]
    if not toks:
        return False
    hits = sum(1 for w in toks if w in ID_FUNCTION_WORDS)
    if len(toks) < 30:
        return hits >= 2
    return hits / len(toks) >= 0.08


# ── chrF++ ───────────────────────────────────────────────────────────────────


def _char_ngrams(text: str, n: int) -> Counter:
    s = re.sub(r"\s+", "", text)
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def _word_ngrams(text: str, n: int) -> Counter:
    toks = re.findall(r"\w+|[^\w\s]", text)
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def chrf(hyp: str, ref: str, char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
    """chrF++ in [0, 1]: mean n-gram precision and recall, then F-beta."""
    precs: list[float] = []
    recs: list[float] = []
    grams = [(_char_ngrams, n) for n in range(1, char_order + 1)]
    grams += [(_word_ngrams, n) for n in range(1, word_order + 1)]
    for fn, n in grams:
        h, r = fn(hyp, n), fn(ref, n)
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        precs.append(overlap / sum(h.values()))
        recs.append(overlap / sum(r.values()))
    if not precs:
        return 0.0
    p = sum(precs) / len(precs)
    r = sum(recs) / len(recs)
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


# ── Scoring ──────────────────────────────────────────────────────────────────


@dataclass
class ScoreConfig:
    preset: str = "akademik"
    metrik_path: str = ""
    min_len_ratio: float = 0.85
    max_len_ratio: float = 1.30
    paragraph_tolerance: int = 0
    metrics_min_words: int = 120
    hard_metrics_min: float = 0.75
    w_similarity: float = 0.5
    w_metrics: float = 0.3
    w_judge: float = 0.2
    failed_gate_scale: float = 0.1
    require_tags: bool = True
    metric_overrides: dict = field(default_factory=dict)


@dataclass
class Score:
    hard: int
    soft: float
    gates: dict
    metric_rows: list
    metrics_score: float
    similarity: dict | None
    judge: float | None
    output_text: str
    report: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _gate(ok: bool, detail: str = "") -> dict:
    return {"ok": bool(ok), "detail": detail}


def check_gates(source: str, output: str, reference: str | None, tags_found: bool, cfg: ScoreConfig) -> dict:
    gates: dict[str, dict] = {}

    out_words = words(output)
    gates["non_empty"] = _gate(len(out_words) >= 5, f"{len(out_words)} words")
    gates["format"] = _gate(tags_found or not cfg.require_tags,
                            "" if tags_found else "no <revisi_akhir> block")
    gates["indonesian"] = _gate(looks_indonesian(output), "")

    src_nums = numbers(source)
    out_nums = numbers(output)
    low_out = {w.lower() for w in out_words}
    missing_nums = sorted(
        n for n in src_nums - out_nums
        if not (n in SMALL_NUMBER_WORDS and SMALL_NUMBER_WORDS[n] in low_out)
    )
    added_nums = sorted(out_nums - src_nums)
    gates["numbers_kept"] = _gate(
        not missing_nums,
        ("missing " + ", ".join(missing_nums[:8])) if missing_nums else "",
    )
    # Invented numbers are as bad as lost ones. Small numbers written as
    # words in the source and as digits in the output are tolerated.
    low_src = {w.lower() for w in words(source)}
    invented = [n for n in added_nums if not (n in SMALL_NUMBER_WORDS and SMALL_NUMBER_WORDS[n] in low_src)]
    gates["no_new_numbers"] = _gate(
        not invented,
        ("added " + ", ".join(invented[:8])) if invented else "",
    )

    missing_refs = sorted(references(source) - references(output))
    gates["references_kept"] = _gate(
        not missing_refs,
        ("missing " + "; ".join(missing_refs[:8])) if missing_refs else "",
    )

    n_src, n_out = len(paragraphs(source)), len(paragraphs(output))
    gates["paragraphs_kept"] = _gate(
        abs(n_src - n_out) <= cfg.paragraph_tolerance,
        f"source {n_src}, output {n_out}",
    )

    n_dash = prose_dashes(output)
    gates["no_prose_dash"] = _gate(n_dash == 0, f"{n_dash} em/en dash in prose" if n_dash else "")

    anchor = reference if reference else source
    n_anchor = max(1, len(words(anchor)))
    ratio = len(out_words) / n_anchor
    gates["length_ok"] = _gate(
        cfg.min_len_ratio <= ratio <= cfg.max_len_ratio,
        f"{len(out_words)} words = {ratio:.2f} x {'reference' if reference else 'source'} "
        f"(allowed {cfg.min_len_ratio:.2f} to {cfg.max_len_ratio:.2f})",
    )
    return gates


def metric_rows(text: str, cfg: ScoreConfig) -> tuple[list[dict], dict | None]:
    mod = load_metrik(cfg.metrik_path or None)
    m = mod.ukur(text)
    if m is None:
        return [], None
    preset = dict(mod.PRESET[cfg.preset])
    for key, rng in (cfg.metric_overrides.get(cfg.preset) or {}).items():
        preset[key] = tuple(rng)
    rows: list[dict] = []
    for key, rng in preset.items():
        if key in GATE_COVERED_ROWS:
            continue
        if m["kata"] < cfg.metrics_min_words and key in SHORT_TEXT_SKIP:
            continue
        st = mod.status(m[key], tuple(rng))
        rows.append({"key": key, "value": round(float(m[key]), 3), "range": list(rng),
                     "status": st, "ok": st == "LULUS"})
    sangkal = int(m.get("sangkal", 0))
    rows.append({"key": "sangkal", "value": sangkal, "range": [None, 0],
                 "status": "LULUS" if sangkal == 0 else "PERIKSA (terlalu tinggi)",
                 "ok": sangkal == 0, "examples": m.get("contoh_sangkal", [])[:2]})
    return rows, m


def similarity(source: str, output: str, reference: str) -> dict:
    base = chrf(source, reference)
    got = chrf(output, reference)
    gain = (got - base) / max(1e-6, 1.0 - base)
    return {"chrf_source": round(base, 4), "chrf_output": round(got, 4),
            "gain": round(gain, 4), "score": round(min(1.0, max(0.0, gain)), 4)}


def score(
    source: str,
    response: str,
    reference: str | None = None,
    cfg: ScoreConfig | None = None,
    judge: float | None = None,
) -> Score:
    """Score a model response. ``judge`` is an optional 0..1 judge score."""
    cfg = cfg or ScoreConfig()
    output, tags_found = extract_revision(response)
    reference = (reference or "").strip() or None

    gates = check_gates(source, output, reference, tags_found, cfg)
    rows, _m = metric_rows(output, cfg) if output else ([], None)
    metrics_score = (sum(1 for r in rows if r["ok"]) / len(rows)) if rows else 0.0
    sim = similarity(source, output, reference) if reference and output else None

    parts: dict[str, tuple[float, float]] = {"metrics": (cfg.w_metrics, metrics_score)}
    if sim is not None:
        parts["similarity"] = (cfg.w_similarity, sim["score"])
    if judge is not None:
        parts["judge"] = (cfg.w_judge, float(judge))
    total_w = sum(w for w, _ in parts.values()) or 1.0
    combined = sum(w * v for w, v in parts.values()) / total_w

    gates_ok = all(g["ok"] for g in gates.values())
    if gates_ok:
        soft = combined
    else:
        soft = cfg.failed_gate_scale * sum(1 for g in gates.values() if g["ok"]) / len(gates)
    hard = int(
        gates_ok
        and metrics_score >= cfg.hard_metrics_min
        and (sim is None or sim["gain"] > 0)
    )
    result = Score(
        hard=hard, soft=round(soft, 4), gates=gates, metric_rows=rows,
        metrics_score=round(metrics_score, 4), similarity=sim, judge=judge,
        output_text=output,
    )
    result.report = format_report(result, cfg)
    return result


def format_report(s: Score, cfg: ScoreConfig) -> str:
    lines = [f"Scorer report (preset {cfg.preset}): hard={s.hard} soft={s.soft:.3f}"]
    failed = {k: g for k, g in s.gates.items() if not g["ok"]}
    if failed:
        lines.append("Failed gates (score capped): " + "; ".join(
            f"{k}" + (f" ({g['detail']})" if g["detail"] else "") for k, g in failed.items()))
    else:
        lines.append("All gates passed.")
    bad = [r for r in s.metric_rows if not r["ok"]]
    lines.append(f"Style metrics passed {len(s.metric_rows) - len(bad)}/{len(s.metric_rows)} "
                 f"(metrics score {s.metrics_score:.2f}).")
    for r in bad:
        lo, hi = r["range"]
        target = f"{lo} to {hi}" if lo is not None and hi is not None else (f"max {hi}" if lo is None else f"min {lo}")
        extra = ""
        if r.get("examples"):
            extra = " e.g. " + " | ".join(r["examples"])
        lines.append(f"  - {r['key']} = {r['value']} (target {target}): {r['status']}{extra}")
    if s.similarity is not None:
        sim = s.similarity
        lines.append(
            f"Closeness to the author's version (chrF++): source {sim['chrf_source']:.3f} -> "
            f"output {sim['chrf_output']:.3f}, normalised gain {sim['gain']:+.3f}."
        )
    if s.judge is not None:
        lines.append(f"Judge score: {s.judge:.2f}")
    return "\n".join(lines)


def failure_summary(s: Score) -> str:
    """Short one-paragraph reason, used as SkillOpt's fail_reason."""
    bits: list[str] = []
    failed = [k for k, g in s.gates.items() if not g["ok"]]
    if failed:
        bits.append("gates failed: " + ", ".join(
            k + (f" ({s.gates[k]['detail']})" if s.gates[k]["detail"] else "") for k in failed))
    bad = [f"{r['key']}={r['value']}" for r in s.metric_rows if not r["ok"]]
    if bad:
        bits.append("metrics PERIKSA: " + ", ".join(bad))
    if s.similarity is not None and s.similarity["gain"] <= 0:
        bits.append(f"no closer to the author's version (gain {s.similarity['gain']:+.3f})")
    return "; ".join(bits)


# ── CLI ──────────────────────────────────────────────────────────────────────


def _read(path: str | None) -> str | None:
    if not path:
        return None
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score a humanizer output offline.")
    ap.add_argument("--source", required=True, help="the AI-style draft that was edited")
    ap.add_argument("--output", required=True, help="the edited text (or a full model response)")
    ap.add_argument("--reference", help="the author's own version, if any")
    ap.add_argument("--preset", default="akademik", choices=["akademik", "ajar", "semiformal"])
    ap.add_argument("--no-require-tags", action="store_true",
                    help="treat --output as plain text without <revisi_akhir> tags")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    cfg = ScoreConfig(preset=args.preset, require_tags=not args.no_require_tags)
    s = score(_read(args.source) or "", _read(args.output) or "", _read(args.reference), cfg)
    if args.json:
        print(json.dumps(s.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(s.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
