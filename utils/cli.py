import argparse
from typing import Dict, Union


def str2bool(value: Union[str, bool]) -> bool:
    """Parse common command-line boolean values."""
    if isinstance(value, bool):
        return value

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False

    raise argparse.ArgumentTypeError(
        f"Expected a boolean value, but received: {value!r}"
    )


def parse_label_mapping(value: Union[str, Dict[int, int]]) -> Dict[int, int]:
    """Parse a label mapping written as 'old:new,old:new'."""
    if isinstance(value, dict):
        return value

    text = value.strip()
    if not text or text.lower() in {"none", "null"}:
        return {}

    mapping: Dict[int, int] = {}
    try:
        for pair in text.split(","):
            old_id, new_id = pair.split(":", maxsplit=1)
            mapping[int(old_id.strip())] = int(new_id.strip())
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(
            "Label mapping must use the form '0:0,20:1,65:2'."
        ) from exc

    return mapping
