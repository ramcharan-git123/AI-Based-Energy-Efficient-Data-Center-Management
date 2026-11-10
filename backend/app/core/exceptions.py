"""Custom Domain Exceptions for AI Data Center Management.

Defines a strict exception hierarchy to guarantee that physical, capacity,
simulation, and dataset invariant violations are never silently suppressed.
"""


class DataCenterException(Exception):
    """Base exception for all domain-specific errors."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


class ConfigurationError(DataCenterException):
    """Raised when environment or configuration parameters are invalid or missing."""


class DatasetNotFoundError(DataCenterException):
    """Raised when a specified raw or interim dataset file cannot be located."""


class DatasetCorruptionError(DataCenterException):
    """Raised when a dataset fails schema verification or contains illegal values."""


class InvariantViolationError(DataCenterException):
    """Raised when a fundamental physical or mathematical invariant is violated."""


class CapacityExceededError(InvariantViolationError):
    """Raised when VM allocation exceeds physical host capacity constraints."""


class HostStateTransitionError(DataCenterException):
    """Raised when an illegal host operational state transition is attempted."""


class SimulationError(DataCenterException):
    """Raised when an error occurs during simulation loop execution."""
