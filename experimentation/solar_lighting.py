"""Classify saved query lighting from its simulated solar position."""

HORIZON_MIN = -1.0
HORIZON_MAX = 5.0


def classify_lighting(row):
    """Group saved query lighting for the matching experiment."""
    original = row["lighting"]
    if original == "twilight":
        return "night"
    if original == "sunrise":
        return "sunrise/sunset"
    if original != "sunset":
        return original
    elevation = float(row["sun_elev"])
    if not -90 <= elevation <= 90:
        raise ValueError(f"Invalid solar elevation: {elevation}")
    if elevation < HORIZON_MIN:
        return "night"
    if elevation > HORIZON_MAX:
        return "low sun"
    return "sunrise/sunset"


def relabel_results(results, query_rows):
    """Attach derived lighting to result rows without modifying source metadata."""
    if results.empty:
        return results.copy()
    labels = {}
    for row in query_rows:
        key = (row["lens"], row["query_id"])
        if key in labels:
            raise ValueError(f"Duplicate query metadata: {key}")
        labels[key] = classify_lighting(row)
    out = results.copy()
    keys = list(zip(out["lens"], out["query_id"]))
    missing = set(keys) - labels.keys()
    if missing:
        raise ValueError(f"Missing query metadata for {len(missing)} results")
    if "source_lighting" not in out:
        out["source_lighting"] = out["lighting"]
    out["lighting"] = [labels[key] for key in keys]
    return out
