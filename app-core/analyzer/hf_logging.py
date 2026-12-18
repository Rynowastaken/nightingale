"""Clean ML/HuggingFace logging helpers and ANSI stripping for analyzer logs.

Suppresses noisy ``transformers`` weight-load-report tables and raw ANSI
progress-bar escape sequences while keeping genuine warnings, errors, and
explicit weight-mismatch failures visible.
"""

from __future__ import annotations

import logging
import os
import re
from contextlib import contextmanager
from typing import Iterator

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
)

_LOAD_REPORT_PATTERNS = (
    "LOAD REPORT",
    "Some weights of",
    "were not initialized from the model checkpoint",
    "were not used when initializing",
    "You should probably TRAIN this model",
    "following keys were not",
)


def strip_ansi(text: str) -> str:
    """Remove ANSI CSI and OSC escape codes from ``text``."""
    if not text or "\x1b" not in text:
        return text
    return _ANSI_ESCAPE_RE.sub("", text)


class _TransformersLoadReportFilter(logging.Filter):
    """Filters verbose transformers weight-load tables without hiding real errors."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.ERROR:
            return True
        msg = record.getMessage()
        for pat in _LOAD_REPORT_PATTERNS:
            if pat in msg:
                return False
        return True


def configure_clean_ml_logging() -> None:
    """Configure environment and loggers to avoid ANSI and load-report spam.

    Does NOT blanket-silence logging: genuine warnings and errors remain visible.
    """
    os.environ.setdefault("NO_COLOR", "1")
    os.environ.setdefault("TERM", "dumb")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

    for logger_name in ("transformers.modeling_utils", "transformers.configuration_utils"):
        lg = logging.getLogger(logger_name)
        if not any(isinstance(f, _TransformersLoadReportFilter) for f in lg.filters):
            lg.addFilter(_TransformersLoadReportFilter())

    try:
        from transformers.utils import logging as hf_logging  # type: ignore[import-not-found]

        hf_logging.disable_progress_bar()
    except Exception:
        pass


@contextmanager
def suppress_transformers_load_report() -> Iterator[None]:
    """Temporarily silence transformers' verbose load-report table during a
    checked ``from_pretrained(..., output_loading_info=True)`` call.

    Callers MUST inspect ``loading_info`` afterwards and fail loudly on any
    unallowlisted missing or unexpected keys.
    """
    modeling_logger = logging.getLogger("transformers.modeling_utils")
    filt = _TransformersLoadReportFilter()
    modeling_logger.addFilter(filt)
    prev_verbosity = None
    hf_logging = None
    try:
        from transformers.utils import logging as _hf_logging  # type: ignore[import-not-found]

        hf_logging = _hf_logging
        prev_verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
    except Exception:
        hf_logging = None
    try:
        yield
    finally:
        modeling_logger.removeFilter(filt)
        if hf_logging is not None and prev_verbosity is not None:
            try:
                hf_logging.set_verbosity(prev_verbosity)
            except Exception:
                pass
