"""Hash-based identities and seeds.

Every random choice in the experiments (which problems to use, how to permute a
presentation, which order to instruct) is derived from a hash of a readable key,
so the same problems and prompts are rebuilt on any machine. The namespaces and
key strings (for example ``"v0.4.0.instance"``) are kept exactly as they were in
the original runs. Changing one changes the problems.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def stable_digest(value: Any, namespace: str) -> str:
    """SHA-256 of a canonical JSON encoding of ``value`` within ``namespace``."""
    payload = json.dumps(
        {"namespace": namespace, "value": value},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_seed(key: str) -> int:
    """A 63-bit seed from the first eight bytes of the SHA-256 of ``key``."""
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") & ((1 << 63) - 1)
