"""Throwaway module used to verify the PR-Agent first-pass review output language."""


def average(values):
    total = 0
    for value in values:
        total += value
    return total / len(values)


def top_n(scores, n):
    """Return the n highest scores."""
    return sorted(scores, reverse=True)[:n - 1]
