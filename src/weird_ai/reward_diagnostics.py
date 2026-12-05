"""
Reward diagnostics utilities for Weird AI.

Chapter 7 focuses on improving GRPO by tracking training metrics, detecting
instability, preventing reward exploitation, and adding format rewards.

This module does not train a model. It gives students tools to inspect whether
the reward signal from Weird AI is healthy enough to use in future training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Iterable, Optional
from collections import Counter
import string


@dataclass
class DiagnosticWarning:
    """A warning produced by reward diagnostics."""

    code: str
    message: str
    severity: str = "warning"
    details: dict = field(default_factory=dict)


@dataclass
class DiagnosticReport:
    """Summary of reward and output diagnostics."""

    reward_count: int
    reward_average: float
    reward_min: float
    reward_max: float
    reward_std: float
    advantage_average: float
    advantage_std: float
    warnings: list[DiagnosticWarning] = field(default_factory=list)


def moving_average(values: Iterable[float], window_size: int = 3) -> list[float]:
    """
    Compute a simple moving average.

    Example:
        [1, 2, 3, 4] with window_size=2 -> [1.0, 1.5, 2.5, 3.5]
    """

    vals = list(values)
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    if not vals:
        return []

    result = []
    for i in range(len(vals)):
        start = max(0, i - window_size + 1)
        window = vals[start : i + 1]
        result.append(sum(window) / len(window))
    return result


def summarize_values(values: Iterable[float]) -> dict:
    """
    Compute count, average, min, max, and population standard deviation.

    Empty input should return count=0 and zeros for the numeric fields.
    """

    vals = list(values)
    if not vals:
        return {
            "count": 0,
            "average": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std": 0.0,
        }

    return {
        "count": len(vals),
        "average": mean(vals),
        "min": min(vals),
        "max": max(vals),
        "std": pstdev(vals),
    }


def advantage_statistics(advantages: Iterable[float]) -> dict:
    """Summarize advantage average and standard deviation."""

    stats = summarize_values(advantages)
    return {
        "average": stats["average"],
        "std": stats["std"],
    }


def detect_reward_collapse(
    rewards: Iterable[float],
    *,
    min_std: float = 0.01,
) -> Optional[DiagnosticWarning]:
    """
    Detect whether rewards have collapsed to nearly identical values.

    Reward collapse matters because GRPO-style learning depends on differences
    within a group. If all rewards are identical, the advantage signal disappears.
    """

    vals = list(rewards)
    if len(vals) < 2:
        return None

    std = pstdev(vals)
    if std < min_std:
        return DiagnosticWarning(
            code="reward_collapse",
            message=f"Reward standard deviation ({std:.4f}) is below the minimum threshold ({min_std}).",
            severity="critical",
            details={"std": std, "min_std": min_std},
        )
    return None


def get_nonempty_lines(text: str) -> list[str]:
    """Return stripped non-empty lines."""

    return [line.strip() for line in text.splitlines() if line.strip()]


def repeated_line_ratio(text: str) -> float:
    """
    Compute the fraction of non-empty lines that are repeated beyond first use.
    """

    lines = get_nonempty_lines(text)
    if not lines:
        return 0.0

    normalized = [line.lower() for line in lines]
    counts = Counter(normalized)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    
    return repeated / len(lines)


def repeated_word_ratio(text: str) -> float:
    """
    Compute the fraction of words that are repeated beyond first use.

    This is a simple heuristic. Lowercase words and strip basic punctuation.
    """

    trans = str.maketrans("", "", string.punctuation)
    clean_text = text.translate(trans).lower()
    words = clean_text.split()
    
    if not words:
        return 0.0

    counts = Counter(words)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    
    return repeated / len(words)


def detect_short_high_reward(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> Optional[DiagnosticWarning]:
    """Detect suspiciously short outputs with high reward."""

    lines = get_nonempty_lines(text)
    if reward >= high_reward and len(lines) < min_lines:
        return DiagnosticWarning(
            code="short_high_reward",
            message=f"Output earned high reward ({reward}) despite having only {len(lines)} lines",
            details={"reward": reward, "line_count": len(lines)},
        )
    return None


def detect_repetition_hacking(
    text: str,
    *,
    max_repeated_line_ratio: float = 0.25,
    max_repeated_word_ratio: float = 0.40,
) -> list[DiagnosticWarning]:
    """Detect possible repetition-based reward hacking."""

    warnings = []
    
    line_ratio = repeated_line_ratio(text)
    if line_ratio > max_repeated_line_ratio:
        warnings.append(
            DiagnosticWarning(
                code="repeated_lines",
                message=f"High repeated line ratio ({line_ratio:.2f}).",
                details={"ratio": line_ratio, "threshold": max_repeated_line_ratio},
            )
        )
        
    word_ratio = repeated_word_ratio(text)
    if word_ratio > max_repeated_word_ratio:
        warnings.append(
            DiagnosticWarning(
                code="repeated_words",
                message=f"High repeated word ratio ({word_ratio:.2f}).",
                details={"ratio": word_ratio, "threshold": max_repeated_word_ratio},
            )
        )
        
    return warnings


def format_reward(
    text: str,
    *,
    target_line_count: int = 8,
    line_tolerance: int = 2,
    min_line_length: int = 5,
    max_line_length: int = 100,
    explanation_markers: Optional[list[str]] = None,
) -> float:
    """
    Compute a simple format reward for lyric output.

    Suggested scoring:
    - 0.25 for non-empty output
    - 0.25 for line count within tolerance
    - 0.25 for most lines within length bounds
    - 0.25 for no explanation markers
    """

    lines = get_nonempty_lines(text)
    if not lines:
        return 0.0

    score = 0.25
    
    if abs(len(lines) - target_line_count) <= line_tolerance:
        score += 0.25

    valid_lengths = sum(1 for line in lines if min_line_length <= len(line) <= max_line_length)
    if valid_lengths >= (len(lines) * 0.75):
        score += 0.25
        
    markers = explanation_markers or ["here are", "explanation:", "revised lyrics:"]
    text_lower = text.lower()
    if not any(m in text_lower for m in markers):
        score += 0.25
        
    return min(max(score, 0.0), 1.0)


def combine_rewards(
    creative_reward: float,
    format_reward_value: float,
    *,
    creative_weight: float = 0.75,
    format_weight: float = 0.25,
) -> float:
    """Combine creative reward and format reward as a weighted average."""

    if creative_weight < 0 or format_weight < 0:
        raise ValueError("Weights cannot be negative")
        
    total_weight = creative_weight + format_weight
    if total_weight == 0:
        return 0.0
        
    combined = (creative_reward * creative_weight + format_reward_value * format_weight) / total_weight
    return min(max(combined, 0.0), 1.0)


def diagnose_rollout(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> list[DiagnosticWarning]:
    """Run output-level diagnostics for one generated rollout."""

    warnings = []
    
    short_warning = detect_short_high_reward(text, reward, min_lines=min_lines, high_reward=high_reward)
    if short_warning:
        warnings.append(short_warning)
        
    warnings.extend(detect_repetition_hacking(text))
    
    return warnings


def build_diagnostic_report(
    rewards: Iterable[float],
    advantages: Iterable[float],
    texts: Optional[list[str]] = None,
) -> DiagnosticReport:
    """Build a diagnostic report for rewards, advantages, and optional rollout texts."""

    r_vals = list(rewards)
    a_vals = list(advantages)
    
    r_stats = summarize_values(r_vals)
    a_stats = advantage_statistics(a_vals)
    
    warnings = []
    
    collapse_warning = detect_reward_collapse(r_vals)
    if collapse_warning:
        warnings.append(collapse_warning)
        
    if texts:
        for text, reward in zip(texts, r_vals):
            warnings.extend(diagnose_rollout(text, reward))
            
    return DiagnosticReport(
        reward_count=r_stats["count"],
        reward_average=r_stats["average"],
        reward_min=r_stats["min"],
        reward_max=r_stats["max"],
        reward_std=r_stats["std"],
        advantage_average=a_stats["average"],
        advantage_std=a_stats["std"],
        warnings=warnings,
    )


def summarize_diagnostic_report(report: DiagnosticReport) -> str:
    """Convert a DiagnosticReport into readable text."""
    lines = [
        f"Rewards (count={report.reward_count}):",
        f"  Avg: {report.reward_average:.4f}",
        f"  Min/max: {report.reward_min:.4f} / {report.reward_max:.4f}",
        f"  St. dev.: {report.reward_std:.4f}",
        f"Advantages:",
        f"  Avg: {report.advantage_average:.4f}",
        f"  St. dev.: {report.advantage_std:.4f}",
        "",
    ]

    if not report.warnings:
        lines.append("No warnings :-)")
    else:
        lines.append(f"Warnings ({len(report.warnings)}):")
        for w in report.warnings:
            lines.append(f"  [{w.severity.upper()}] {w.code}: {w.message}")
            if w.details:
                lines.append(f"           Details: {w.details}")
                
    return "\n".join(lines)