"""Custom exception hierarchy for FinanceAI.

All application-specific exceptions inherit from ``FinanceAIException``,
enabling callers to catch the entire family with a single except clause
while still being able to discriminate on subtypes when needed.
"""


class FinanceAIException(Exception):
    """Base exception for all FinanceAI application errors.

    Args:
        message: Human-readable description of the error.
    """

    def __init__(self, message: str = "An unexpected error occurred.") -> None:
        super().__init__(message)
        self.message = message

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(message={self.message!r})"


class ConfigurationException(FinanceAIException):
    """Raised when the application cannot be configured correctly.

    Typical causes include missing or invalid environment variables,
    malformed configuration files, or conflicting settings.

    Args:
        message: Description of the configuration problem.
    """

    def __init__(self, message: str = "Configuration error.") -> None:
        super().__init__(message)


class InfrastructureException(FinanceAIException):
    """Raised when an infrastructure component fails.

    Typical causes include unreachable databases, unavailable external
    services, or file-system permission errors.

    Args:
        message: Description of the infrastructure problem.
    """

    def __init__(self, message: str = "Infrastructure error.") -> None:
        super().__init__(message)
