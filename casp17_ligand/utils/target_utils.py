"""Validation of the optional `targets` allowlist shared by the inference scripts."""

from typing import Iterable, Optional, Set


def resolve_target_filter(value, available: Iterable[str]) -> Optional[Set[str]]:
    """Turn cfg.targets into a set of target names, or None when unset.

    Raises instead of silently matching nothing: an unquoted Hydra override such
    as `targets=[9E83]` arrives as the float 9e+83, so the run would skip the
    target and exit 0.  Pass target names quoted: "targets=['9E83']".
    """
    if not value:
        return None
    items = value.split(",") if isinstance(value, str) else list(value)
    non_str = [t for t in items if not isinstance(t, str)]
    if non_str:
        raise ValueError(
            f"targets contains non-string values {non_str} -- Hydra parsed an unquoted "
            f"name as a number; quote it, e.g. \"targets=['9E83']\""
        )
    targets = {t.strip() for t in items}
    missing = sorted(targets - set(available))
    if missing:
        raise ValueError(f"Requested targets have no input file: {missing}")
    return targets
