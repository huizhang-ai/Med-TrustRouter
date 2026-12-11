import hashlib


def stable_split(trial_id: str) -> str:
    """Deterministic split: 40% learn, 20% dev, 40% held-out test."""
    bucket = int(hashlib.sha256(trial_id.encode("utf-8")).hexdigest(), 16) % 10
    if bucket < 4:
        return "learn"
    if bucket < 6:
        return "dev"
    return "test"
