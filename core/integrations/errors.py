"""Adapter failures. Messages are machine codes, because text could carry personal data."""

from __future__ import annotations


class IntegrationError(Exception):
    """Base class for failures of a client's system."""


class SlotTaken(IntegrationError):
    """The system definitely refused the write because the slot is occupied."""


class IntegrationUnavailable(IntegrationError):
    """The request definitely did not take effect, for example the connection was refused."""


class OutcomeUnknown(IntegrationError):
    """The write may have happened. A timeout is this, never a refusal."""


class ConfirmationRequired(Exception):
    """The caller did not agree to exactly these booking details."""


class CredentialError(Exception):
    """Stored credentials are missing or cannot be decrypted."""
