import time


class TokenCostCounter:
    """Centralized token and cost tracking with context manager support."""

    def __init__(self):
        self.total_tokens = 0
        self.total_cost = 0.0
        self.operations = []  # Track individual operations for debugging

    def add(self, tokens: int, cost: float, operation: str = ""):
        """Add tokens and cost for a specific operation."""
        self.total_tokens += tokens
        self.total_cost += cost

        if operation:
            self.operations.append({
                'operation': operation,
                'tokens': tokens,
                'cost': cost,
                'timestamp': time.time()
            })

    def get_totals(self):
        """Get current totals."""
        return self.total_tokens, self.total_cost

    def reset(self):
        """Reset counters."""
        self.total_tokens = 0
        self.total_cost = 0.0
        self.operations = []

    def get_breakdown(self):
        """Get a detailed breakdown of operations."""
        return self.operations.copy()

    def __enter__(self):
        """Context manager entry."""
        self.reset()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        pass