"""Idempotent methods-manifest and structured run-log utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

MANIFEST_FILENAME = "MASTER_Nevada_Wind_CMIP6_Methods_Manifest.csv"


def update_methods_manifest(log_dir: Path, step_id: str, metadata: Mapping[str, object]) -> Path:
    """Upsert a single step entry into `MASTER_Nevada_Wind_CMIP6_Methods_Manifest.csv`."""
    log_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = log_dir / MANIFEST_FILENAME

    row_dict = {"Step": str(step_id), **dict(metadata)}
    new_row = pd.DataFrame([row_dict])

    if manifest_path.is_file():
        existing = pd.read_csv(manifest_path)
        if "Step" in existing.columns:
            existing = existing[existing["Step"].astype(str) != str(step_id)]
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row

    combined.to_csv(manifest_path, index=False)
    return manifest_path


def write_step_log(log_dir: Path, filename: str, title: str, sections: Mapping[str, object]) -> Path:
    """Write a clean, human-readable methodology and summary text log."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / filename
    lines = [
        "NEVADA WIND CMIP6 STUDY",
        title,
        "=" * 78,
        "",
    ]
    for heading, body in sections.items():
        lines.append(f"{heading}:")
        if isinstance(body, pd.DataFrame):
            lines.append(body.to_string(index=False))
        else:
            lines.append(str(body))
        lines.append("")

    log_path.write_text("\n".join(lines), encoding="utf-8")
    return log_path
