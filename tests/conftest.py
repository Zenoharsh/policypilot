from __future__ import annotations

import os

# Tests must never depend on a developer's local overrides.
os.environ.pop("ACME_TODAY", None)
