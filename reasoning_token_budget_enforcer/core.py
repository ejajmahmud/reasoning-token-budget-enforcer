"""Enforces dynamic <thinking> reasoning token budgets and detects repetitive n-gram loops."""
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Sequence, Tuple


class ReasoningBudgetError(ValueError):
    """Raised on unknown complexity tiers or invalid reasoning budget configuration."""


DEFAULT_TIER_BUDGETS: Dict[str, int] = {
    "low": 512,
    "medium": 2048,
    "high": 8192,
    "critical": 16384,
}


@dataclass(frozen=True)
class ReasoningBudgetConfig:
    """Configuration for tier token caps and n-gram degeneration detection."""
    tier_budgets: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_TIER_BUDGETS))
    ngram_size: int = 4
    max_ngram_repeats: int = 3
    warn_ratio: float = 0.8
    open_tag: str = "<thinking>"
    close_tag: str = "</thinking>"

    def __post_init__(self) -> None:
        if not self.tier_budgets or any(v <= 0 for v in self.tier_budgets.values()):
            raise ReasoningBudgetError("All tier budgets must be positive integers")
        if self.ngram_size < 2 or self.max_ngram_repeats < 2:
            raise ReasoningBudgetError("ngram_size and max_ngram_repeats must be >= 2")
        if not (0.0 < self.warn_ratio <= 1.0):
            raise ReasoningBudgetError("warn_ratio must be in (0.0, 1.0]")


@dataclass(frozen=True)
class MonitorDecision:
    """Real-time control signal emitted while monitoring reasoning tokens."""
    status: str  # "continue", "warn_budget", "stop_budget_exceeded", "stop_loop_detected"
    reasoning_tokens_used: int
    budget_limit: int
    action_token: Optional[str] = None
    repeated_ngram: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class BudgetReport:
    """Summary of reasoning compute efficiency for a completed or halted trace."""
    tier: str
    budget_limit: int
    reasoning_tokens_used: int
    answer_tokens_used: int
    utilization_ratio: float
    loop_detected: bool
    budget_exceeded: bool
    repeated_ngram: Optional[Tuple[str, ...]]


class ReasoningStreamMonitor:
    """Monitors streaming reasoning tokens for tier budget exhaustion and n-gram loops."""

    def __init__(self, tier: str, config: Optional[ReasoningBudgetConfig] = None) -> None:
        self.config = config or ReasoningBudgetConfig()
        if tier not in self.config.tier_budgets:
            raise ReasoningBudgetError(f"Unknown complexity tier: {tier!r}")
        self.tier = tier
        self.budget_limit = self.config.tier_budgets[tier]

        self._in_thinking = False
        self._thinking_closed = False
        self._reasoning_tokens = 0
        self._answer_tokens = 0
        self._window: Deque[str] = deque(maxlen=self.config.ngram_size)
        self._ngram_counts: Counter = Counter()
        self._loop_detected = False
        self._budget_exceeded = False
        self._repeated_ngram: Optional[Tuple[str, ...]] = None

    def feed_token(self, token: str) -> MonitorDecision:
        """Process a single stream token and return control decision."""
        if token == self.config.open_tag and not self._thinking_closed:
            self._in_thinking = True
            return MonitorDecision("continue", self._reasoning_tokens, self.budget_limit)

        if token == self.config.close_tag and self._in_thinking:
            self._in_thinking = False
            self._thinking_closed = True
            return MonitorDecision("continue", self._reasoning_tokens, self.budget_limit)

        if not self._in_thinking:
            self._answer_tokens += 1
            return MonitorDecision("continue", self._reasoning_tokens, self.budget_limit)

        self._reasoning_tokens += 1
        norm = token.strip().lower()
        if norm:
            self._window.append(norm)
            if len(self._window) == self.config.ngram_size:
                gram = tuple(self._window)
                self._ngram_counts[gram] += 1
                if self._ngram_counts[gram] >= self.config.max_ngram_repeats:
                    self._loop_detected = True
                    self._repeated_ngram = gram
                    self._in_thinking = False
                    self._thinking_closed = True
                    return MonitorDecision(
                        status="stop_loop_detected",
                        reasoning_tokens_used=self._reasoning_tokens,
                        budget_limit=self.budget_limit,
                        action_token=self.config.close_tag,
                        repeated_ngram=gram,
                    )

        if self._reasoning_tokens >= self.budget_limit:
            self._budget_exceeded = True
            self._in_thinking = False
            self._thinking_closed = True
            return MonitorDecision(
                status="stop_budget_exceeded",
                reasoning_tokens_used=self._reasoning_tokens,
                budget_limit=self.budget_limit,
                action_token=self.config.close_tag,
            )

        if self._reasoning_tokens >= int(self.budget_limit * self.config.warn_ratio):
            return MonitorDecision("warn_budget", self._reasoning_tokens, self.budget_limit)

        return MonitorDecision("continue", self._reasoning_tokens, self.budget_limit)

    def feed_tokens(self, tokens: Sequence[str]) -> MonitorDecision:
        """Feed a sequence of tokens, returning immediately on any stop signal."""
        last = MonitorDecision("continue", self._reasoning_tokens, self.budget_limit)
        for tok in tokens:
            last = self.feed_token(tok)
            if last.status.startswith("stop_"):
                return last
        return last

    def report(self) -> BudgetReport:
        """Return final reasoning compute utilization and degeneration report."""
        return BudgetReport(
            tier=self.tier,
            budget_limit=self.budget_limit,
            reasoning_tokens_used=self._reasoning_tokens,
            answer_tokens_used=self._answer_tokens,
            utilization_ratio=round(self._reasoning_tokens / self.budget_limit, 4),
            loop_detected=self._loop_detected,
            budget_exceeded=self._budget_exceeded,
            repeated_ngram=self._repeated_ngram,
        )
