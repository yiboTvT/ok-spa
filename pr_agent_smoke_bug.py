"""Temporary file for the AI first-pass review smoke test; safe to delete with the smoke PR."""


def average(values):
    if not values:
        raise ValueError("values must not be empty")
    total = 0
    for value in values:
        total += value
    return total / len(values)


def strongest(entries, key):
    if not entries:
        raise ValueError("entries must not be empty")
    best = entries[0]
    for entry in entries:
        if key(entry) > key(best):
            best = entry
    return best

def top_n(scores, n):
    """Return the n highest scores."""
    return sorted(scores, reverse=True)[:n - 1]
