"""List the family catalog: ``python -m families``."""

from __future__ import annotations

from families.catalog import FAMILIES


def main() -> None:
    for key in sorted(FAMILIES):
        family = FAMILIES[key]
        stages = "+".join(
            stage
            for stage, present in (
                ("pretrain", family.pretrain_entry),
                ("frozen-trainers", family.trainers),
                ("posttrain", family.posttrain_entry),
            )
            if present
        )
        print(f"{key:14} {family.status:11} {family.atom:7} {stages:36} {family.summary}")


if __name__ == "__main__":
    main()
