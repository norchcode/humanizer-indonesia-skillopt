"""SkillOpt environment adapter for the humanizer-indonesia skill.

One rollout = one target-model call. The system prompt is the current skill
document (the thing SkillOpt edits) plus a frozen appendix of reference files.
The user prompt holds one passage to edit. The scorer in ``scorer.py`` turns
the response into SkillOpt's ``hard`` and ``soft`` scores, and its report is
saved in ``conversation.json`` so the reflection step can see why a rollout
lost points.
"""
from __future__ import annotations

import json
import os
import re
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable

from skillopt.datasets.base import BatchSpec
from skillopt.envs.base import EnvAdapter
from skillopt.envs.task_output import confined_task_output_dir

from .dataloader import HumanizerLoader
from .prompts import (
    JUDGE_SYSTEM,
    JUDGE_USER,
    build_appendix,
    build_system_prompt,
    build_user_prompt,
)
from .scorer import REPO_ROOT, ScoreConfig, failure_summary, score, words

ChatFn = Callable[[str, str], str]


def resolve_path(p: str | Path) -> Path:
    """Absolute, or relative to the working directory, else to the repo root."""
    path = Path(p)
    if path.is_absolute() or path.exists():
        return path.resolve()
    return (REPO_ROOT / path).resolve()


class HumanizerAdapter(EnvAdapter):
    def __init__(
        self,
        split_dir: str = "",
        data_path: str = "",
        split_mode: str = "ratio",
        split_ratio: str = "4:2:4",
        split_seed: int = 42,
        split_output_dir: str = "",
        workers: int = 4,
        analyst_workers: int = 4,
        failure_only: bool = False,
        minibatch_size: int = 8,
        edit_budget: int = 2,
        seed: int = 42,
        limit: int = 0,
        max_completion_tokens: int = 8192,
        exec_timeout: int = 300,
        reasoning_effort: str = "",
        default_preset: str = "akademik",
        metrik_path: str = "skill/scripts/metrik.py",
        appendix_files: list | None = None,
        min_len_ratio: float = 0.85,
        max_len_ratio: float = 1.30,
        paragraph_tolerance: int = 0,
        metrics_min_words: int = 120,
        hard_metrics_min: float = 0.75,
        w_similarity: float = 0.5,
        w_metrics: float = 0.3,
        w_judge: float = 0.2,
        use_judge: bool = False,
        require_tags: bool = True,
        metric_overrides: dict | None = None,
        chat_retries: int = 3,
    ) -> None:
        self.workers = max(1, int(workers))
        self.analyst_workers = analyst_workers
        self.failure_only = failure_only
        self.minibatch_size = minibatch_size
        self.edit_budget = edit_budget
        self.max_completion_tokens = int(max_completion_tokens)
        self.exec_timeout = int(exec_timeout) if exec_timeout else None
        self.reasoning_effort = reasoning_effort or None
        self.use_judge = bool(use_judge)
        self.chat_retries = int(chat_retries)

        self.score_cfg = ScoreConfig(
            preset=default_preset,
            metrik_path=str(resolve_path(metrik_path)),
            min_len_ratio=float(min_len_ratio),
            max_len_ratio=float(max_len_ratio),
            paragraph_tolerance=int(paragraph_tolerance),
            metrics_min_words=int(metrics_min_words),
            hard_metrics_min=float(hard_metrics_min),
            w_similarity=float(w_similarity),
            w_metrics=float(w_metrics),
            w_judge=float(w_judge),
            require_tags=bool(require_tags),
            metric_overrides=dict(metric_overrides or {}),
        )
        files = appendix_files if appendix_files is not None else ["skill/references/id-ai-tells.md"]
        self.appendix = build_appendix([resolve_path(f) for f in files])

        self.dataloader = HumanizerLoader(
            default_preset=default_preset,
            split_dir=split_dir,
            data_path=str(resolve_path(data_path)) if data_path else "",
            split_mode=split_mode,
            split_ratio=split_ratio,
            split_seed=split_seed,
            split_output_dir=split_output_dir,
            seed=seed,
            limit=limit,
        )
        # Tests inject a fake model here. None = use SkillOpt's target backend.
        self.chat_fn: ChatFn | None = None
        self.judge_fn: ChatFn | None = None

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def setup(self, cfg: dict) -> None:
        super().setup(cfg)
        self.dataloader.setup(cfg)

    def get_dataloader(self):
        return self.dataloader

    def build_env_from_batch(self, batch: BatchSpec, **kwargs):
        return list(batch.payload or [])

    def build_train_env(self, batch_size: int, seed: int, **kwargs):
        batch = self.dataloader.build_train_batch(batch_size=batch_size, seed=seed, **kwargs)
        return self.build_env_from_batch(batch, **kwargs)

    def build_eval_env(self, env_num: int, split: str, seed: int, **kwargs):
        batch = self.dataloader.build_eval_batch(env_num=env_num, split=split, seed=seed, **kwargs)
        return self.build_env_from_batch(batch, **kwargs)

    def get_task_types(self) -> list[str]:
        seen: list[str] = []
        for it in self.dataloader.train_items + self.dataloader.val_items + self.dataloader.test_items:
            tt = str(it.get("task_type") or "akademik")
            if tt not in seen:
                seen.append(tt)
        return seen or ["akademik"]

    def build_reference_text(self, item: dict) -> str:
        ref = str(item.get("reference") or "").strip()
        if not ref:
            return ""
        return "Author's own version of this passage (hidden from the target model):\n" + ref

    # ── Model calls ────────────────────────────────────────────────────────

    def _chat(self, system: str, user: str) -> str:
        if self.chat_fn is not None:
            return self.chat_fn(system, user)
        from skillopt.model import chat_target

        text, _meta = chat_target(
            system=system,
            user=user,
            max_completion_tokens=self.max_completion_tokens,
            retries=self.chat_retries,
            reasoning_effort=self.reasoning_effort,
            timeout=self.exec_timeout,
        )
        return text or ""

    def _judge(self, source: str, output: str) -> float | None:
        user = JUDGE_USER.format(source=source, output=output)
        try:
            if self.judge_fn is not None:
                raw = self.judge_fn(JUDGE_SYSTEM, user)
            else:
                from skillopt.model import chat_target

                raw, _ = chat_target(system=JUDGE_SYSTEM, user=user, max_completion_tokens=512,
                                     retries=self.chat_retries, timeout=self.exec_timeout)
        except Exception:
            return None
        m = re.search(r'"skor"\s*:\s*([1-5])', raw or "")
        return (int(m.group(1)) - 1) / 4 if m else None

    # ── Rollout ────────────────────────────────────────────────────────────

    def _rollout_one(self, item: dict, system: str, out_dir: str) -> dict:
        user = build_user_prompt(item["source"], item["preset"], item.get("voice", ""))
        error = ""
        try:
            response = self._chat(system, user)
        except Exception as exc:  # keep the batch going; the item just scores 0
            response = ""
            error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

        cfg = replace(self.score_cfg, preset=item["preset"])
        reference = item.get("reference") or None
        judge = None
        if self.use_judge and response:
            from .scorer import extract_revision

            judge = self._judge(item["source"], extract_revision(response)[0])
        s = score(item["source"], response, reference, cfg, judge)

        pred_dir = confined_task_output_dir(out_dir, item["id"], map_unsafe=True)
        os.makedirs(pred_dir, exist_ok=True)
        conversation = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": response or f"[no response: {error}]"},
            {"role": "system", "content": s.report},
        ]
        with open(os.path.join(pred_dir, "conversation.json"), "w", encoding="utf-8") as f:
            json.dump(conversation, f, ensure_ascii=False, indent=2)
        with open(os.path.join(pred_dir, "score.json"), "w", encoding="utf-8") as f:
            json.dump(s.to_dict(), f, ensure_ascii=False, indent=2)
        with open(os.path.join(pred_dir, "revisi.md"), "w", encoding="utf-8") as f:
            f.write(s.output_text + "\n")

        reason = failure_summary(s)
        if error:
            reason = f"model call failed: {error}" + (f"; {reason}" if reason else "")
        return {
            "id": item["id"],
            "hard": s.hard,
            "soft": s.soft,
            "n_turns": 1,
            "fail_reason": reason,
            "task_type": item.get("task_type", item["preset"]),
            "task_description": (
                f"Edit an AI-sounding Indonesian passage so it reads as human writing "
                f"(preset {item['preset']}, {len(words(item['source']))} words)."
            ),
            "predicted_answer": s.output_text,
            "reference_text": self.build_reference_text(item),
            "gates_failed": [k for k, g in s.gates.items() if not g["ok"]],
            "metrics_score": s.metrics_score,
            "similarity_gain": (s.similarity or {}).get("gain"),
            "judge": s.judge,
        }

    def rollout(self, env_manager, skill_content: str, out_dir: str, **kwargs) -> list[dict]:
        items: list[dict] = list(env_manager)
        os.makedirs(out_dir, exist_ok=True)
        system = build_system_prompt(skill_content, self.appendix)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(self._rollout_one, it, system, out_dir) for it in items]
            return [f.result() for f in futures]
