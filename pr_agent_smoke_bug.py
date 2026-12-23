"""Temporary file for the AI first-pass review smoke test; safe to delete with the smoke PR."""


def average(values):
    total = 0
    for value in values:
        total += value
    return total / len(values)


def strongest(entries, key):
    best = entries[0]
    for entry in entries:
        if key(entry) > key(best):
            best = entry
    return best
