"""Deterministic, sticky, capacity-exact random assignment.

Each Monday the top `pool_size` at-risk accounts that have NEVER been assigned before are
ranked by a salted SHA-256 hash of their id; the first `treat_per_week` go to treatment and
the rest to control. This guarantees exactly `treat_per_week` contacts (an independent coin
flip per account overflows capacity in roughly half of all weeks), is reproducible from the
salt alone, and is independent of the risk score. Once assigned, an account keeps its arm
forever and is analysed once, at its first eligible week.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


def hash_unit(account_id, salt: str) -> float:
    h = hashlib.sha256(f"{salt}:{account_id}".encode()).hexdigest()
    return int(h[:15], 16) / float(16**15)


class AssignmentStore:
    """Append-only assignment table: account_id -> (arm, first_week). Never re-randomizes."""

    def __init__(self, path: Path | None = None):
        self.path = path
        if path is not None and Path(path).exists():
            self.table = pd.read_parquet(path)
        else:
            self.table = pd.DataFrame(
                columns=["account_id", "arm", "assigned_week", "risk_score", "pool_rank", "hash_u"]
            )

    @property
    def assigned_ids(self) -> set:
        return set(self.table["account_id"].tolist())

    def arm_of(self, account_id) -> str | None:
        row = self.table.loc[self.table["account_id"] == account_id, "arm"]
        return None if row.empty else str(row.iloc[0])

    def assign_week(
        self,
        scored: pd.DataFrame,
        week,
        pool_size: int,
        treat_per_week: int,
        salt: str,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        """scored: columns account_id, score for every eligible account this week.

        Eligible = never assigned and (if given) score >= threshold. The cohort is the
        `pool_size` highest-risk eligible accounts; it is split 1:1 by hash rank with at most
        `treat_per_week` treated (capacity). Eligible accounts beyond the cohort stay unassigned
        and can enter a later cohort.
        """
        fresh = scored[~scored["account_id"].isin(self.assigned_ids)]
        if threshold is not None:
            fresh = fresh[fresh["score"] >= threshold]
        pool = fresh.sort_values("score", ascending=False, kind="stable").head(pool_size).copy()
        pool["pool_rank"] = range(1, len(pool) + 1)
        pool["hash_u"] = [hash_unit(a, salt) for a in pool["account_id"]]
        pool = pool.sort_values("hash_u", kind="stable")
        n_treat = min(treat_per_week, (len(pool) + 1) // 2)
        pool["arm"] = ["treatment" if i < n_treat else "control" for i in range(len(pool))]
        pool["assigned_week"] = pd.Timestamp(week)
        new = pool.rename(columns={"score": "risk_score"})[
            ["account_id", "arm", "assigned_week", "risk_score", "pool_rank", "hash_u"]
        ]
        self.table = new if self.table.empty else pd.concat([self.table, new], ignore_index=True)
        return new

    def save(self) -> None:
        if self.path is not None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self.table.to_parquet(self.path, index=False)
