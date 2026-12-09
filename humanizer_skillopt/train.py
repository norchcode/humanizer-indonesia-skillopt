"""``humanizer-train``: SkillOpt's train CLI with the humanizer_id env added.

Same flags as ``skillopt-train``. Example:

    humanizer-train --config configs/humanizer_id.yaml --backend claude
"""
from __future__ import annotations


def main() -> None:
    from scripts import train as skillopt_train

    from ._register import patch

    patch(skillopt_train)
    skillopt_train.main()


if __name__ == "__main__":
    main()
