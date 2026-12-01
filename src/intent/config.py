# src/intent/config.py
"""Load and validate the intent settings."""

from pathlib import Path

import yaml

from src.intent.knowledge import PATTERNS

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT_DIR / "configs" / "intent.yaml"


def _get(settings, *keys):
    node = settings
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _is_number(value):
    # bool is a subclass of int in Python, so exclude it explicitly.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_intent_settings(settings):
    """Raises ValueError listing every problem found in the `intent` section."""
    errors = []

    def number(keys, low, high):
        name = ".".join(keys)
        value = _get(settings, *keys)
        if not _is_number(value):
            errors.append(f"{name}: missing or not a number")
            return None
        if not low <= value <= high:
            errors.append(f"{name}: {value} is outside [{low}, {high}]")
        return value

    # Strength base weights.
    strong = number(("strength_base", "S"), 0.0, 5.0)
    weak = number(("strength_base", "W"), 0.0, 5.0)
    detail = number(("strength_base", "-"), 0.0, 5.0)
    if detail not in (None, 0):
        errors.append("strength_base.-: detail-only signs must have weight 0")
    if None not in (strong, weak) and strong < weak:
        errors.append("strength_base: S must not be weaker than W")

    # Pattern bonuses must match the patterns in knowledge.py exactly.
    bonuses = _get(settings, "pattern_bonus")
    if not isinstance(bonuses, dict):
        errors.append("pattern_bonus: missing or not a mapping")
    else:
        expected = {pattern["name"] for pattern in PATTERNS}
        for name in sorted(expected - set(bonuses)):
            errors.append(f"pattern_bonus: no bonus for pattern {name}")
        for name in sorted(set(bonuses) - expected):
            errors.append(f"pattern_bonus: '{name}' is not a pattern in knowledge.py")
        for name in sorted(expected & set(bonuses)):
            value = number(("pattern_bonus", name), 0.0, 2.0)
            if value is not None and value <= 0:
                errors.append(f"pattern_bonus.{name}: must be above 0")

    # Context nudges.
    for key in ("scene_nudge", "object_nudge", "memory_nudge"):
        number(("context", key), 0.0, 1.0)
    number(("context", "close_gap"), 0.0, 1.0)

    # Thresholds, plus requirement R2: emergencies are easy to activate, hard to skip asking.
    normal = number(("thresholds", "min_score"), 0.0, 2.0)
    emergency = number(("thresholds", "min_score_emergency"), 0.0, 2.0)
    medical = number(("thresholds", "min_score_medical"), 0.0, 2.0)
    number(("thresholds", "confirm_gap"), 0.0, 1.0)
    confirm = number(("thresholds", "confirm_confidence"), 0.0, 1.0)
    confirm_emergency = number(("thresholds", "confirm_emergency_confidence"), 0.0, 1.0)
    if None not in (normal, emergency) and emergency > normal:
        errors.append("thresholds: min_score_emergency must not be above min_score (R2)")
    if None not in (medical, emergency) and medical < emergency:
        errors.append("thresholds: min_score_medical must not be below min_score_emergency (R2)")
    if None not in (medical, normal) and medical > normal:
        errors.append("thresholds: min_score_medical must not be above min_score")
    if None not in (confirm, confirm_emergency) and confirm_emergency < confirm:
        errors.append("thresholds: confirm_emergency_confidence must not be below confirm_confidence (R2)")

    # Memory.
    full = number(("memory", "full_weight_seconds"), 0.0, 86400.0)
    zero = number(("memory", "zero_weight_seconds"), 0.0, 86400.0)
    if None not in (full, zero) and zero <= full:
        errors.append("memory: zero_weight_seconds must be greater than full_weight_seconds")
    recent = number(("memory", "recent_min_weight"), 0.0, 1.0)
    if recent == 0:
        errors.append("memory.recent_min_weight: must be above 0")
    cap = number(("memory", "max_records"), 1, 100000)
    if cap is not None and int(cap) != cap:
        errors.append("memory.max_records: must be a whole number")

    if errors:
        raise ValueError("Invalid intent settings:\n  - " + "\n  - ".join(errors))


def load_intent_config(path=None):
    """Loads the YAML file and returns the full config dict ({"intent": {...}})."""
    path = Path(path) if path else DEFAULT_PATH

    if not path.exists():
        raise FileNotFoundError(f"Intent settings file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict) or "intent" not in config:
        raise ValueError(f"{path} must have a top-level 'intent:' section")

    validate_intent_settings(config["intent"])
    return config


if __name__ == "__main__":
    loaded = load_intent_config()
    print(f"OK: {DEFAULT_PATH.name} is valid "
          f"({len(loaded['intent']['pattern_bonus'])} pattern bonuses).")