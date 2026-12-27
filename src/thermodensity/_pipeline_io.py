"""Internal filesystem helpers for package-owned preparation runs."""

from pathlib import Path
import json

import pandas as pd

from .reference import read_json, sha256_file


def contained_path(root, relative):
    root = Path(root).expanduser().resolve()
    relative = Path(relative)

    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative path: {relative}")

    path = (root / relative).resolve()

    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Path escapes its root: {relative}")

    return path


def save_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")

    temporary.write_text(
        json.dumps(
            content,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def save_csv(table, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    table.to_csv(temporary)
    temporary.replace(path)


def read_time_csv(path, index_column="issue_time_utc", dtype=None):
    table = pd.read_csv(
        path,
        index_col=index_column,
        dtype=dtype,
    )
    table.index = pd.to_datetime(
        table.index, utc=True, errors="raise"
    )

    if (
        table.empty
        or table.index.hasnans
        or table.index.has_duplicates
        or not table.index.is_monotonic_increasing
    ):
        raise ValueError(f"Invalid timeline: {path}")

    if "target_end_utc" in table:
        table["target_end_utc"] = pd.to_datetime(
            table["target_end_utc"],
            utc=True,
            errors="raise",
        )

    return table


def artifact_record(path, root):
    root = Path(root).resolve()
    path = Path(path).resolve()

    if not path.is_relative_to(root) or path == root:
        raise ValueError("Artifact must be inside the preparation run.")

    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
    }


def verified_artifact(record, root):
    path = contained_path(root, record["path"])

    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Artifact checksum mismatch: {path}")

    return path
