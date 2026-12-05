"""
data/case_catalog.py
====================
Train/validation/test case manager.

Case = (init_time, lead_h) pair corresponding to one RL episode.

Calendar-based split strategy to prevent data leakage:
  Training set: 2020-01-01 to 2024-12-31 (4 years)
  Validation set: 2025-01-01 to 2025-02-28 (2 months)
  Test set: 2025-05-01 to 2025-08-31 (cases confirmed by NWP-Benchmark)

Case file format (JSON):
  {"cases": [{"init_time": "YYYYMMDDHH", "lead_times": [24,48,...]}, ...]}
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_LEAD_TIMES = [24, 48, 72, 120, 168, 240]
DEFAULT_INIT_HOURS = [0, 12]


@dataclass
class CaseRecord:
    """Single episode case."""
    init_time: datetime
    lead_h: int

    def to_dict(self) -> dict:
        return {
            "init_time": self.init_time.strftime("%Y%m%d%H"),
            "lead_h": self.lead_h,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CaseRecord":
        ts = str(d["init_time"])
        if len(ts) == 10:
            dt = datetime.strptime(ts, "%Y%m%d%H")
        else:
            dt = datetime.fromisoformat(ts)
        return cls(init_time=dt, lead_h=int(d["lead_h"]))


class CaseCatalog:
    """
    Case catalog manager.

    Can load from JSON or generate dynamically from date ranges.
    Supports shuffling, batch iteration, and filtering.

    Usage::

        cat = CaseCatalog.from_json("data/splits/train_cases.json")
        for record in cat.iter_shuffled():
            state = env.reset(record.init_time, record.lead_h)
            ...
    """

    def __init__(
        self,
        records: List[CaseRecord],
        split_name: str = "unknown",
        metadata: Optional[dict] = None,
    ):
        self.records = records
        self.split_name = split_name
        self.metadata = metadata or {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> CaseRecord:
        return self.records[idx]

    def __iter__(self) -> Iterator[CaseRecord]:
        return iter(self.records)

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, path: str | Path, split_name: Optional[str] = None) -> "CaseCatalog":
        """Load a case catalog from JSON."""
        path = Path(path)
        with open(path) as f:
            data = json.load(f)

        records = []
        for entry in data.get("cases", []):
            it = entry["init_time"]
            for lh in entry.get("lead_times", DEFAULT_LEAD_TIMES):
                records.append(CaseRecord(
                    init_time=datetime.strptime(str(it), "%Y%m%d%H"),
                    lead_h=int(lh),
                ))

        name = split_name or data.get("split_name", path.stem)
        meta = {k: v for k, v in data.items() if k not in ("cases",)}
        logger.info(f"[CaseCatalog] Loaded {path} from {len(records)} cases（split={name}）")
        return cls(records, split_name=name, metadata=meta)

    @classmethod
    def generate(
        cls,
        start: str,
        end: str,
        lead_times: Optional[List[int]] = None,
        init_hours: Optional[List[int]] = None,
        split_name: str = "generated",
    ) -> "CaseCatalog":
        """
        Generate all cases within a date range.

        Parameters
        ----------
        start/end    : "YYYY-MM-DD" format
        lead_times   : forecast lead-time list in hours, default [24,48,72,120,168,240]
        init_hours   : initialization hours per day, default [0, 12]
        """
        lead_times = lead_times or DEFAULT_LEAD_TIMES
        init_hours = init_hours or DEFAULT_INIT_HOURS

        dt_start = datetime.strptime(start, "%Y-%m-%d")
        dt_end = datetime.strptime(end, "%Y-%m-%d")

        records = []
        current = dt_start
        while current <= dt_end:
            for hour in init_hours:
                init_dt = current.replace(hour=hour)
                for lh in lead_times:
                    records.append(CaseRecord(init_time=init_dt, lead_h=lh))
            current += timedelta(days=1)

        meta = {
            "start": start,
            "end": end,
            "lead_times": lead_times,
            "init_hours": init_hours,
        }
        logger.info(f"[CaseCatalog] Generated {len(records)} cases（{start} ~ {end}）")
        return cls(records, split_name=split_name, metadata=meta)

    # ------------------------------------------------------------------
    # Iteration methods
    # ------------------------------------------------------------------

    def iter_shuffled(self, seed: Optional[int] = None) -> Iterator[CaseRecord]:
        """Iterate after shuffling without modifying the original list."""
        indices = list(range(len(self.records)))
        rng = random.Random(seed)
        rng.shuffle(indices)
        for i in indices:
            yield self.records[i]

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ) -> Iterator[List[CaseRecord]]:
        """Iterate in batches."""
        records = list(self.iter_shuffled(seed) if shuffle else self)
        for i in range(0, len(records), batch_size):
            yield records[i : i + batch_size]

    def filter_by_lead(self, lead_h: int) -> "CaseCatalog":
        """Filter cases to selected lead times."""
        filtered = [r for r in self.records if r.lead_h == lead_h]
        return CaseCatalog(filtered, split_name=f"{self.split_name}_lead{lead_h}")

    def filter_by_season(self, months: List[int]) -> "CaseCatalog":
        """Filter cases to selected seasons given by month lists."""
        filtered = [r for r in self.records if r.init_time.month in months]
        return CaseCatalog(filtered, split_name=f"{self.split_name}_season")

    def curriculum_split(
        self, easy_leads: Optional[List[int]] = None
    ) -> Tuple["CaseCatalog", "CaseCatalog"]:
        """
        Curriculum split: return (easy_catalog, hard_catalog).
        easy = short-to-medium range（≤72h），hard = long range（>72h）。
        """
        easy_leads = easy_leads or [24, 48, 72]
        easy = [r for r in self.records if r.lead_h in easy_leads]
        hard = [r for r in self.records if r.lead_h not in easy_leads]
        return (
            CaseCatalog(easy, split_name=f"{self.split_name}_easy"),
            CaseCatalog(hard, split_name=f"{self.split_name}_hard"),
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save_json(self, path: str | Path) -> None:
        """Save the case catalog to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Group by init_time to reduce file size
        grouped: dict = {}
        for r in self.records:
            key = r.init_time.strftime("%Y%m%d%H")
            if key not in grouped:
                grouped[key] = set()
            grouped[key].add(r.lead_h)

        cases = [
            {"init_time": k, "lead_times": sorted(v)}
            for k, v in sorted(grouped.items())
        ]

        data = {
            "split_name": self.split_name,
            "total_cases": len(self.records),
            **self.metadata,
            "cases": cases,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"[CaseCatalog] Saved to {path}，total {len(cases)} init_times")

    def stats(self) -> dict:
        """Return case statistics."""
        if not self.records:
            return {"total": 0}

        init_times = [r.init_time for r in self.records]
        lead_dist: dict = {}
        for r in self.records:
            lead_dist[r.lead_h] = lead_dist.get(r.lead_h, 0) + 1

        return {
            "total": len(self.records),
            "split_name": self.split_name,
            "date_range": f"{min(init_times).strftime('%Y-%m-%d')} ~ {max(init_times).strftime('%Y-%m-%d')}",
            "lead_distribution": lead_dist,
            "n_unique_inits": len(set(init_times)),
        }


def create_default_splits(output_dir: str | Path) -> None:
    """
    Generate default split files once; load from JSON afterward.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    lead_times = [24, 48, 72, 120, 168, 240]

    # training set：2020–2024
    train = CaseCatalog.generate(
        "2020-01-01", "2024-12-31",
        lead_times=lead_times, split_name="train"
    )
    train.save_json(output_dir / "train_cases.json")

    # validation set：2025 Jan–Feb
    val = CaseCatalog.generate(
        "2025-01-01", "2025-02-28",
        lead_times=lead_times, split_name="val"
    )
    val.save_json(output_dir / "val_cases.json")

    # test set: 2025 May-Aug (cases confirmed by NWP-Benchmark)
    test = CaseCatalog.generate(
        "2025-05-01", "2025-08-31",
        lead_times=lead_times, split_name="test"
    )
    test.save_json(output_dir / "test_cases.json")

    print(f"Generated data split files at {output_dir}:")
    for split, cat in [("train", train), ("val", val), ("test", test)]:
        s = cat.stats()
        print(f"  {split}: {s['total']} cases, {s['n_unique_inits']} init_times")


if __name__ == "__main__":
    create_default_splits(Path(__file__).parent / "splits")
