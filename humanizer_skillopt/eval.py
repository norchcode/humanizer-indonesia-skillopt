"""``humanizer-eval``: SkillOpt's eval-only CLI with the humanizer_id env added.

Same flags as ``skillopt-eval``. Example:

    humanizer-eval --config configs/humanizer_id.yaml --skill skill/SKILL.md \
        --split test --backend claude --out_root runs/eval-seed
"""
from __future__ import annotations


def main() -> None:
    from scripts import eval_only as skillopt_eval

    from ._register import patch

    patch(skillopt_eval)
    skillopt_eval.main()


if __name__ == "__main__":
    main()
