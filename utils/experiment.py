"""Structured and atomic persistence for experiment artifacts."""

from __future__ import annotations

import csv
import json
import platform
import re
import sys
from argparse import Namespace
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_name(value: str) -> str:
    name = _SAFE_NAME.sub("-", value.strip()).strip("-._")
    if not name:
        raise ValueError("run and experiment names must contain a letter or number")
    return name


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Namespace):
        return {key: _json_value(item) for key, item in vars(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class ExperimentPaths:
    root: Path
    run: Path
    figures: Path
    metrics: Path


class ExperimentRun:
    """Owns one immutable run directory and all files written beneath it."""

    def __init__(self, paths: ExperimentPaths, started_at: datetime):
        self.paths = paths
        self.started_at = started_at

    @property
    def run_dir(self) -> Path:
        return self.paths.run

    @classmethod
    def create(
        cls,
        output_dir: str | Path,
        experiment_name: str,
        config: Mapping[str, Any] | Namespace,
        run_name: str | None = None,
        now: datetime | None = None,
    ) -> "ExperimentRun":
        started_at = now or datetime.now().astimezone()
        if started_at.tzinfo is None:
            started_at = started_at.astimezone()
        root = Path(output_dir).expanduser().resolve()
        experiment = _safe_name(experiment_name)
        suffix = f"_{_safe_name(run_name)}" if run_name else ""
        day_dir = root / experiment / started_at.strftime("%Y-%m-%d")
        base_name = started_at.strftime("%H-%M-%S-%f") + suffix

        run_dir = day_dir / base_name
        for collision_index in range(1000):
            candidate = run_dir if collision_index == 0 else day_dir / f"{base_name}_{collision_index:03d}"
            try:
                candidate.mkdir(parents=True, exist_ok=False)
                run_dir = candidate
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(f"could not allocate a unique run directory under {day_dir}")

        figures = run_dir / "figures"
        metrics = run_dir / "metrics"
        figures.mkdir()
        metrics.mkdir()
        instance = cls(ExperimentPaths(root, run_dir, figures, metrics), started_at)
        instance.save_json("config.json", config)
        instance.save_json(
            "manifest.json",
            {
                "status": "running",
                "started_at": started_at.isoformat(),
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            },
        )
        return instance

    def _contained_path(self, relative_path: str | Path) -> Path:
        target = (self.run_dir / relative_path).resolve()
        if target != self.run_dir and self.run_dir not in target.parents:
            raise ValueError("artifact path must remain inside the run directory")
        return target

    @staticmethod
    def _atomic_replace_text(target: Path, content: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp")
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(target)

    def save_json(self, relative_path: str | Path, payload: Any) -> Path:
        target = self._contained_path(relative_path)
        content = json.dumps(_json_value(payload), ensure_ascii=False, indent=2, sort_keys=True)
        self._atomic_replace_text(target, content + "\n")
        return target

    def save_metrics(
        self,
        columns: Mapping[str, Sequence[Any]],
        filename: str = "training_metrics.csv",
    ) -> Path:
        if not columns:
            raise ValueError("at least one metric column is required")
        lengths = {len(values) for values in columns.values()}
        if len(lengths) != 1:
            raise ValueError("all metric columns must have the same length")

        target = self._contained_path(Path("metrics") / filename)
        temporary = target.with_name(f".{target.name}.tmp")
        fieldnames = list(columns)
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row_index in range(lengths.pop()):
                writer.writerow({name: values[row_index] for name, values in columns.items()})
        temporary.replace(target)
        return target

    def save_figure(self, figure, filename: str, dpi: int = 160, close: bool = True) -> Path:
        name = Path(filename)
        if not name.suffix:
            name = name.with_suffix(".png")
        target = self._contained_path(Path("figures") / name.name)
        temporary = target.with_name(f".{target.stem}.tmp{target.suffix}")
        figure.savefig(temporary, dpi=dpi, bbox_inches="tight")
        temporary.replace(target)
        if close:
            from matplotlib import pyplot as plt

            plt.close(figure)
        return target

    def finish(self, summary: Mapping[str, Any] | None = None, status: str = "completed") -> Path:
        finished_at = datetime.now().astimezone()
        manifest = {
            "status": status,
            "started_at": self.started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "duration_seconds": (finished_at - self.started_at).total_seconds(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        }
        if summary:
            manifest["summary"] = _json_value(summary)
        return self.save_json("manifest.json", manifest)
