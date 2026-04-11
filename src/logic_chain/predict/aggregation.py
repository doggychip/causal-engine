"""Multi-path aggregation strategies."""

from __future__ import annotations


def aggregate_noisy_or(confidences: list[float]) -> float:
    """Noisy-OR: 1 - prod(1 - c_i). Independent paths reinforce."""
    result = 1.0
    for c in confidences:
        result *= (1.0 - c)
    return 1.0 - result


def aggregate_max(confidences: list[float]) -> float:
    """Take the maximum confidence across paths."""
    return max(confidences) if confidences else 0.0


def aggregate_sum_clipped(confidences: list[float]) -> float:
    """Sum confidences, clipped to [0, 1]."""
    return min(1.0, sum(confidences))


def aggregate_effect(magnitudes: list[float], confidences: list[float]) -> float:
    """Confidence-weighted average of magnitudes across paths."""
    total_weight = sum(confidences)
    if total_weight == 0:
        return 0.0
    return sum(m * c for m, c in zip(magnitudes, confidences)) / total_weight


def aggregate_delay(delays: list[float], confidences: list[float]) -> float | None:
    """Confidence-weighted minimum delay (fastest plausible path)."""
    valid = [(d, c) for d, c in zip(delays, confidences) if d is not None]
    if not valid:
        return None
    total_weight = sum(c for _, c in valid)
    if total_weight == 0:
        return valid[0][0]
    return sum(d * c for d, c in valid) / total_weight
