"""Select per-judge cosine thresholds from a complete development log."""
from .protocol import evaluate, read_run, validate_cache
from .protocol_report import summarize


def rank(row):
    return (row["exact"], row["correct"], -row["fp"],
            -abs(row["step"] - 65), row["step"])


def tune(rows, logs, sim):
    validate_cache(rows, sim)
    grid, thresholds = {}, {}
    for path in logs:
        model, calls = read_run(rows, path)
        if model in grid:
            raise ValueError("Duplicate model")
        if any("error" in r["result"] for r in calls.values()):
            raise ValueError("Development log contains failed calls")
        grid[model] = []
        for step in range(101):
            summary = summarize([evaluate(row, "hybrid", calls, sim["values"][row["id"]], step/100)
                                 for row in rows])
            grid[model].append(dict(step=step, **{k: summary[k] for k in
                                                   ("exact", "correct", "fp", "fn", "preferred")}))
        thresholds[model] = max(grid[model], key=rank)["step"]/100
    if not grid:
        raise ValueError("Expected development logs")
    return thresholds, grid
