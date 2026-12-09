"""Load the local, reviewed cohort decisions without distributing any identifiers."""

from functools import lru_cache
import json
from pathlib import Path
import re


@lru_cache(maxsize=1)
def cohort_rules():
    path = Path(__file__).resolve().parents[1] / "baseline_inputs" / "local_exclusions.json"
    if not path.is_file():
        raise FileNotFoundError(f"Restore the reviewed local cohort configuration at {path}")
    rules = json.loads(path.read_text(encoding="utf-8"))
    fields = {"quarantine", "post_reset", "shared_origin"}
    if not isinstance(rules, dict) or set(rules) != fields | {"extra_training"}:
        raise ValueError("Unexpected local cohort configuration")
    extra = rules["extra_training"]
    singles = [rules[key] for key in fields]
    if not isinstance(extra, list) or not all(
        isinstance(value, str) and re.fullmatch(r"sub-\d{3}", value)
        for value in singles + extra
    ):
        raise ValueError("Invalid local cohort identifiers")
    if (len(extra) != 14 or len(set(extra)) != 14 or len(set(singles)) != 3
            or rules["quarantine"] in extra
            or not {rules["post_reset"], rules["shared_origin"]}.issubset(extra)):
        raise ValueError("Inconsistent local training cohort or exclusions")
    return rules
