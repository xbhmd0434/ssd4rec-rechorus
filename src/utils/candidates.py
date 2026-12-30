"""Decode the fixed negative candidates without evaluating arbitrary CSV content."""
import json


def parse_candidates(value):
    """All four released datasets use 99 positive integer IDs, in original order."""
    try:
        items = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError as exc:
        raise ValueError("neg_items must be a JSON array of item IDs") from exc
    if not isinstance(items, list) or len(items) != 99 or any(
        type(item) is not int or not 0 < item < 2**63 for item in items
    ):
        raise ValueError("neg_items must contain 99 positive integer IDs")
    return items
