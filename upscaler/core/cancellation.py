"""Shared cancellation signal for an active enhancement job."""


class ProcessingCancelled(Exception):
    """Raised when the user cancels model setup or video processing."""
