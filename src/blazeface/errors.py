"""Domain exception hierarchy for the BlazeFace runtime and compiler."""

from __future__ import annotations

__all__: tuple[str, ...] = (
    "AbiError",
    "BlazeFaceError",
    "ConfigurationError",
    "VerificationError",
)


class BlazeFaceError(Exception):
    """Base exception raised by BlazeFace control, ABI, and runtime planes.

    Attributes:
        args: Standard exception message tuple.
    """


class ConfigurationError(BlazeFaceError, ValueError):
    """Raised when configuration fields violate domain or geometric invariants.

    Attributes:
        args: Standard exception message tuple.
    """


class AbiError(BlazeFaceError, RuntimeError):
    """Raised when cross-language C11 ABI layout or native status validation fails.

    Attributes:
        args: Standard exception message tuple.
    """


class VerificationError(BlazeFaceError, RuntimeError):
    """Raised when numerical parity, shape invariants, or artifact checks fail.

    Attributes:
        args: Standard exception message tuple.
    """
