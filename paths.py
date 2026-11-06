"""Path resolution. This is the only module that turns environment variables
into filesystem paths, which is what keeps absolute paths out of the source."""

import os
from pathlib import Path


class PrivateDataUnavailable(RuntimeError):
    """Raised when restricted in-house data is required but not configured."""


def data_root() -> Path:
    """Root for public and generated artifacts. Defaults to ./data."""
    return Path(os.environ.get("ASOFORMER_DATA", "data"))


def private_root() -> Path:
    """Root for unredacted in-house data. No default: absence is an error,
    because silently falling back would risk reading the wrong files."""
    value = os.environ.get("ASOFORMER_PRIVATE_DATA")
    if not value:
        raise PrivateDataUnavailable(
            "This step requires the unredacted in-house data, which is not "
            "distributed with this repository.\n"
            "Set ASOFORMER_PRIVATE_DATA to the directory containing it; see "
            "derive/PRIVATE_INPUTS.md for the expected files and columns."
        )
    return Path(value)
