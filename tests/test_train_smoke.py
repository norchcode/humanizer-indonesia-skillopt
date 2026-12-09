"""End-to-end wiring test: the real SkillOpt trainer against a fake local
OpenAI-compatible server. No real model is called.

The fake target returns the author's version only when the skill contains a
marker line, and the fake optimizer always proposes appending that line. So a
working pipeline must reflect, accept the edit at the validation gate, and
score better on test than the seed skill.
"""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MARK = "## Catatan latih"
EDIT = {"op": "append", "content": MARK + "\n- Kurangi konektor di awal kalimat.\n", "support_count": 2}
OPTIMIZER_REPLY = {
    "batch_size": 1,
    "failure_summary": [{"failure_type": "konektor", "count": 1, "description": "konektor berlebih"}],
    "patch": {"reasoning": "fake", "edits": [EDIT]},
    "edits": [EDIT],
    "reasoning": "fake",
}


def _make_server(items):
    ref = {d["source"]: (d.get("reference") or d["source"]) for d in items}
    calls = {"target": 0, "optimizer": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))

            def text(m):
                c = m["content"]
                return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c)

            system = " ".join(text(m) for m in body["messages"] if m["role"] == "system")
            user = " ".join(text(m) for m in body["messages"] if m["role"] == "user")
            m = re.search(r"<teks_asli>\n(.*)\n</teks_asli>", user, re.S)
            if m and "# Lampiran rujukan" in system:
                calls["target"] += 1
                src = m.group(1)
                out = ref.get(src, src) if MARK in system else src
                content = f"Audit.\n<revisi_akhir>\n{out}\n</revisi_akhir>"
            else:
                calls["optimizer"] += 1
                content = json.dumps(OPTIMIZER_REPLY, ensure_ascii=False)
            payload = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, calls


@pytest.fixture
def fake_backend(tmp_path, monkeypatch):
    base = [json.loads(l) for l in (ROOT / "data" / "example.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    items = []
    for i in range(12):
        row = dict(base[i % len(base)])
        row["id"] = f"{row['id']}-k{i:02d}"
        items.append(row)
    data = tmp_path / "pairs.jsonl"
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    server, calls = _make_server(items)
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(var, "127.0.0.1,localhost")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "fake")
    monkeypatch.chdir(ROOT)
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield data, url, calls
    server.shutdown()


def _backend_args(url):
    return ["--backend", "openai_compatible", "--openai_compatible_base_url", url,
            "--openai_compatible_model", "fake"]


def test_train_loop_accepts_an_edit(fake_backend, tmp_path, monkeypatch):
    data, url, calls = fake_backend
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [
        "humanizer-train", "--config", "configs/humanizer_id.yaml", *_backend_args(url),
        "--data_path", str(data), "--out_root", str(out), "--num_epochs", "1", "--batch_size", "4",
    ])
    from humanizer_skillopt.train import main

    main()
    assert calls["optimizer"] > 0
    assert MARK in (out / "best_skill.md").read_text(encoding="utf-8")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_accepts"] >= 1
    assert summary["test_soft"] > summary["baseline_test_soft"]


def test_eval_only_runs(fake_backend, tmp_path, monkeypatch):
    data, url, calls = fake_backend
    out = tmp_path / "eval"
    monkeypatch.setattr(sys, "argv", [
        "humanizer-eval", "--config", "configs/humanizer_id.yaml", "--skill", "skill/SKILL.md",
        "--split", "test", *_backend_args(url), "--data_path", str(data), "--out_root", str(out),
    ])
    from humanizer_skillopt.eval import main

    main()
    assert calls["target"] >= 1
    assert any(out.rglob("conversation.json"))
