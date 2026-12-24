"""CSV readers for matched score pairs and long-form inter-rater data."""
import csv
from pathlib import Path
from typing import Sequence


def read_csv(path: Path, required: Sequence[str]) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        header = reader.fieldnames or []
        if len(header) != len(set(header)):
            raise ValueError("CSV contains duplicate column names")
        missing = set(required) - set(header)
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
        rows = []
        for n, row in enumerate(reader, 2):
            if None in row or any(row.get(field) is None for field in required):
                raise ValueError(f"Malformed data at CSV row {n}")
            rows.append(row)
    if not rows:
        raise ValueError("CSV contains no data rows")
    return rows


def score_columns(path: Path, columns: Sequence[str], *, id_column: str = "id",
                  cluster_column: str | None = None) -> tuple[list[list[float]], list[str] | None]:
    required = [id_column, *columns] + ([cluster_column] if cluster_column else [])
    if len(required) != len(set(required)):
        raise ValueError("ID, score, and cluster column names must be distinct")
    rows = read_csv(path, required)
    ids, scores, clusters = set(), [[] for _ in columns], []
    for n,row in enumerate(rows,2):
        ident = row[id_column].strip()
        if not ident or ident in ids:
            raise ValueError(f"Missing or duplicate matched-pair ID at row {n}")
        ids.add(ident)
        for col, values in zip(columns, scores):
            try:
                values.append(float(row[col]))
            except ValueError as exc:
                raise ValueError(f"Missing or invalid score column {col!r} at row {n}; resolve missing pairs explicitly") from exc
        if cluster_column:
            key = row[cluster_column].strip()
            if not key:
                raise ValueError(f"Missing cluster at row {n}")
            clusters.append(key)
    return scores, clusters if cluster_column else None


def rating_matrix(path: Path, *, item_column: str = "item_id",
                  rater_column: str = "rater_id", rating_column: str = "rating",
                  numeric: bool = False, raters: Sequence[str] | None = None) -> tuple[list[list], list[str], list[str]]:
    if len({item_column, rater_column, rating_column})!=3:
        raise ValueError("Item, rater and rating column names must be distinct")
    rows = read_csv(path, [item_column,rater_column,rating_column])
    panel, items, reviewers = {}, {}, {}
    for n,row in enumerate(rows,2):
        item, rater = row[item_column].strip(), row[rater_column].strip()
        if not item or not rater or (item,rater) in panel:
            raise ValueError(f"Missing or duplicate item/rater pair at row {n}")
        items[item], reviewers[rater] = None,None
        value = row[rating_column].strip()
        try:
            panel[item,rater] = (float(value) if numeric else value) if value else None
        except ValueError as exc:
            raise ValueError(f"Invalid numeric rating at row {n}") from exc
    selected = list(reviewers) if raters is None else list(raters)
    if len(selected)<2 or len(selected)!=len(set(selected)) or not set(selected).issubset(reviewers):
        raise ValueError("Select at least two unique known raters")
    return [[panel.get((i,r)) for r in selected] for i in items],list(items),selected
