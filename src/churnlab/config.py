"""Load the YAML config and derive the backtest / experiment calendar from it."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def _d(value: str | date) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def first_monday_after(day: date) -> date:
    """First Monday strictly after `day`."""
    nxt = day + timedelta(days=1)
    return nxt + timedelta(days=(7 - nxt.weekday()) % 7)


@dataclass(frozen=True)
class Calendar:
    """All scoring Mondays, grouped into train / validation / test / experiment blocks.

    Gap rule: the first Monday of each block is strictly later than the previous
    block's last Monday + horizon_days, so no earlier label window is still open when
    the later block is scored.
    """

    first_monday: date
    train_end: date
    val_start: date
    val_end: date
    test_start: date
    test_end: date
    exp_start: date
    exp_end: date
    horizon_days: int  # label horizon + renewal grace period (label lag)
    data_end_fixed: date | None = None

    @property
    def data_end(self) -> date:
        """Last day of data: fixed by the dataset (KKBox) or long enough for every experiment
        label window to close (synthetic)."""
        if self.data_end_fixed is not None:
            return self.data_end_fixed
        return self.exp_end + timedelta(days=self.horizon_days + 1)

    @staticmethod
    def mondays(start: date, end: date) -> list[date]:
        out, d = [], start
        while d <= end:
            out.append(d)
            d += timedelta(days=7)
        return out

    def block(self, name: str) -> list[date]:
        return {
            "train": self.mondays(self.first_monday, self.train_end),
            "val": self.mondays(self.val_start, self.val_end),
            "test": self.mondays(self.test_start, self.test_end),
            "experiment": self.mondays(self.exp_start, self.exp_end),
        }[name]

    def all_mondays(self) -> list[date]:
        return self.mondays(self.first_monday, self.exp_end)

    def assign_block(self, monday: date) -> str | None:
        for name in ("train", "val", "test", "experiment"):
            blk = self.block(name)
            if blk[0] <= monday <= blk[-1]:
                return name
        return None  # a gap week: scored but never used for fitting or evaluation


class Config:
    def __init__(self, raw: dict[str, Any], path: Path):
        self.raw = raw
        self.path = path

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path_of(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def seed(self) -> int:
        return int(self.raw["project"]["seed"])

    @property
    def horizon(self) -> int:
        return int(self.raw["scoring"]["horizon_days"])

    @property
    def capacity(self) -> int:
        return int(self.raw["scoring"]["capacity"])

    @cached_property
    def calendar(self) -> Calendar:
        s, sp, ex = self.raw["scoring"], self.raw["splits"], self.raw["experiment"]
        h = int(s["horizon_days"]) + int(s.get("grace_days", 0))
        first = _d(s["first_monday"])
        train_end = _d(sp["train_end"])
        val_start = first_monday_after(train_end + timedelta(days=h))
        val_end = val_start + timedelta(weeks=int(sp["val_weeks"]) - 1)
        test_start = first_monday_after(val_end + timedelta(days=h))
        test_end = test_start + timedelta(weeks=int(sp["test_weeks"]) - 1)
        exp_start = first_monday_after(test_end + timedelta(days=h))
        exp_end = exp_start + timedelta(weeks=int(ex["enrollment_weeks"]) - 1)
        fixed = _d(s["data_end"]) if s.get("data_end") else None
        return Calendar(
            first, train_end, val_start, val_end, test_start, test_end, exp_start, exp_end, h, fixed
        )


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path or os.environ.get("CHURNLAB_CONFIG", DEFAULT_CONFIG))
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(raw, path)
