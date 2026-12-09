#!/usr/bin/env python3
"""Turn your own writing into training pairs.

Your text is cut into passages of a few paragraphs. A model rewrites each
passage in a typical "AI Indonesian" style. That rewrite becomes the
``source`` the skill must fix, and your original becomes the ``reference``
the scorer compares against.

    python tools/make_pairs.py data/tulisan/*.md --preset akademik \
        --out data/pairs.jsonl --backend claude --model claude-sonnet-5-5

    # look at the passages and the prompt without calling any model
    python tools/make_pairs.py data/tulisan/*.md --dry-run

Pairs whose rewrite lost a number, a citation or a paragraph are dropped and
listed, so the gates in the scorer stay fair.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanizer_skillopt.prompts import AIFY_SYSTEM_HEAD, AIFY_USER  # noqa: E402
from humanizer_skillopt.scorer import (  # noqa: E402
    numbers,
    paragraphs,
    references,
    words,
)

AI_TAG_RE = re.compile(r"<versi_ai>\s*(.*?)\s*</versi_ai>", re.S | re.I)
SKIP_PARA_RE = re.compile(r"^\s*(#|\||!\[|```|\$\$|>)")


def passages(text: str, min_words: int, max_words: int) -> list[str]:
    """Group consecutive prose paragraphs into passages of min..max words."""
    out: list[str] = []
    buf: list[str] = []
    n = 0
    for para in paragraphs(text):
        if SKIP_PARA_RE.match(para):  # headings, tables, figures, code, quotes
            if n >= min_words:
                out.append("\n\n".join(buf))
            buf, n = [], 0
            continue
        w = len(words(para))
        if buf and n + w > max_words:
            if n >= min_words:
                out.append("\n\n".join(buf))
            buf, n = [], 0
        buf.append(para.strip())
        n += w
        if n >= min_words and len(buf) >= 2:
            out.append("\n\n".join(buf))
            buf, n = [], 0
    if buf and n >= min_words:
        out.append("\n\n".join(buf))
    return out


def check_pair(original: str, ai: str) -> list[str]:
    problems: list[str] = []
    if numbers(original) - numbers(ai):
        problems.append("lost numbers " + ", ".join(sorted(numbers(original) - numbers(ai))[:5]))
    if references(original) - references(ai):
        problems.append("lost references " + "; ".join(sorted(references(original) - references(ai))[:5]))
    if len(paragraphs(original)) != len(paragraphs(ai)):
        problems.append(f"paragraphs {len(paragraphs(original))} -> {len(paragraphs(ai))}")
    ratio = len(words(ai)) / max(1, len(words(original)))
    if not 0.8 <= ratio <= 1.6:
        problems.append(f"length ratio {ratio:.2f}")
    return problems


def make_chat(backend: str, model: str, max_tokens: int, timeout: int):
    from skillopt.model import chat_target, set_target_backend, set_target_deployment
    from skillopt.model.common import normalize_backend_name

    set_target_backend(normalize_backend_name(backend))
    if model:
        set_target_deployment(model)

    def chat(system: str, user: str) -> str:
        text, _ = chat_target(system=system, user=user, max_completion_tokens=max_tokens,
                              retries=3, timeout=timeout)
        return text or ""

    return chat


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="your own .md or .txt files")
    ap.add_argument("--preset", default="akademik", choices=["akademik", "ajar", "semiformal"])
    ap.add_argument("--out", default="data/pairs.jsonl")
    ap.add_argument("--min-words", type=int, default=150)
    ap.add_argument("--max-words", type=int, default=380)
    ap.add_argument("--tells", default=str(ROOT / "skill" / "references" / "id-ai-tells.md"),
                    help="reference file describing AI tells, shown to the rewriting model")
    ap.add_argument("--backend", default="claude")
    ap.add_argument("--model", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true", help="split and show the prompt, call nothing")
    args = ap.parse_args(argv)

    chunks: list[tuple[str, str]] = []
    for path in args.inputs:
        text = Path(path).read_text(encoding="utf-8")
        for i, p in enumerate(passages(text, args.min_words, args.max_words), 1):
            pid = hashlib.sha1(p.encode("utf-8")).hexdigest()[:10]
            chunks.append((f"{Path(path).stem}-{i:03d}-{pid}", p))
    print(f"{len(chunks)} passages from {len(args.inputs)} file(s)")
    if not chunks:
        return 1

    tells = Path(args.tells).read_text(encoding="utf-8") if args.tells else ""
    system = AIFY_SYSTEM_HEAD + ("\n\n# Rujukan ciri tulisan AI\n\n" + tells if tells else "")

    if args.dry_run:
        for cid, p in chunks[:3]:
            print(f"\n--- {cid} ({len(words(p))} words, {len(paragraphs(p))} paragraphs)\n{p[:400]}...")
        print(f"\n--- system prompt: {len(system)} chars; user prompt example:\n"
              + AIFY_USER.format(text=chunks[0][1])[:600])
        return 0

    chat = make_chat(args.backend, args.model, args.max_tokens, args.timeout)

    def run(chunk: tuple[str, str]) -> tuple[str, str, str, list[str]]:
        cid, original = chunk
        try:
            raw = chat(system, AIFY_USER.format(text=original))
        except Exception as exc:
            return cid, original, "", [f"model error {type(exc).__name__}: {exc}"]
        m = AI_TAG_RE.search(raw)
        ai = m.group(1).strip() if m else ""
        if not ai:
            return cid, original, "", ["no <versi_ai> block"]
        return cid, original, ai, check_pair(original, ai)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(run, chunks))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with out.open("w", encoding="utf-8") as f:
        for cid, original, ai, problems in results:
            if problems:
                print(f"  dropped {cid}: {'; '.join(problems)}")
                continue
            f.write(json.dumps({"id": cid, "source": ai, "reference": original,
                                "preset": args.preset, "task_type": args.preset},
                               ensure_ascii=False) + "\n")
            kept += 1
    print(f"wrote {kept} pairs to {out} ({len(results) - kept} dropped)")
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
