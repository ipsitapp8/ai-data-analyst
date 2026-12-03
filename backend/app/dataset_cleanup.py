"""Clean a dataset that was stored before upload cleaning dropped the exported row-index column.

New uploads are cleaned at ingest (app/ingest.py). A file stored earlier still has the index as its first column
("column_1", or "Unnamed: 0" for a file kept as uploaded), so it reads as one more numeric column and is counted in the
column total. This writes the cleaned file as a NEW VERSION of the same dataset: the stored original and every analysis
already run on it are untouched and stay reproducible; new questions use the cleaned version. Nothing is changed unless
the first column is confirmed to be exactly the row positions (ingest.stored_index_column); an id column is never dropped.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from app import config, ingest
from app.dataset_versions import add_version, latest_version
from app.models import Dataset
from app.profiling import load_and_profile_csv


def clean_stored_index(db: Session, dataset: Dataset) -> dict:
    """{"cleaned": bool, "dropped": column | None, "reason": str, "version": int | None}."""
    current = latest_version(db, dataset)
    path = Path(current.filepath if current else dataset.filepath)
    if not path.exists():
        return {"cleaned": False, "dropped": None, "version": current.version_number if current else None,
                "reason": "The stored file is not available on disk, so it was not changed."}
    frame = pd.read_csv(path)
    column = ingest.stored_index_column(frame)
    version = current.version_number if current else None
    if column is None:
        return {"cleaned": False, "dropped": None, "version": version,
                "reason": "No exported row-index column was found (the first column is not an unnamed column holding "
                          "exactly the row positions), so the dataset was left as it is."}
    target = config.UPLOADS_DIR / f"{uuid.uuid4().hex}_{Path(dataset.filename).stem}_cleaned.csv"
    frame.drop(columns=[column]).to_csv(target, index=False)
    _, profile = load_and_profile_csv(str(target))
    profile["ingestion"] = {"notes": [f"The first column ('{column}') held only the row numbers of the original file (an "
                                      "index saved with it); it was dropped in this version."]}
    new = add_version(db, dataset, filename=dataset.filename, filepath=str(target), profile=profile)
    return {"cleaned": True, "dropped": column, "version": new.version_number,
            "reason": f"Dropped '{column}' (the exported row index). Version {new.version_number} is the cleaned data; "
                      f"version {version} and the analyses run on it are unchanged."}
