from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

from ..core import (
    DEFAULT_MEDIA_LIMITS,
    InputNormalizationError,
    MediaBundle,
    MediaItem,
    unwrap_optional_scalar,
)


def collect_bundles(values: Any) -> MediaBundle:
    if values is None:
        return MediaBundle()
    candidates = values if isinstance(values, (list, tuple)) else [values]
    items: list[MediaItem] = []

    def visit(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, MediaBundle):
            items.extend(value.items)
            return
        if isinstance(value, (list, tuple)):
            for child in value:
                visit(child)
            return
        raise InputNormalizationError(
            f"media must contain OLLAMA_IMAGE_LIST_MEDIA bundles, received {type(value).__name__}."
        )

    for candidate in candidates:
        visit(candidate)
    return MediaBundle(tuple(items)).reindexed()


def combine_bundles(*bundles: MediaBundle) -> MediaBundle:
    combined = MediaBundle(
        tuple(item for bundle in bundles for item in bundle.items)
    ).reindexed()
    image_count = sum(item.kind == "image" for item in combined.items)
    audio_count = sum(item.kind == "audio" for item in combined.items)
    encoded_bytes = sum(len(item.payload) for item in combined.items)
    if image_count > DEFAULT_MEDIA_LIMITS.max_images:
        raise InputNormalizationError(
            f"Combined image count exceeds the configured limit of {DEFAULT_MEDIA_LIMITS.max_images}."
        )
    if audio_count > DEFAULT_MEDIA_LIMITS.max_audio_items:
        raise InputNormalizationError(
            f"Combined audio count exceeds the configured limit of {DEFAULT_MEDIA_LIMITS.max_audio_items}."
        )
    if encoded_bytes > DEFAULT_MEDIA_LIMITS.max_total_encoded_bytes:
        raise InputNormalizationError(
            "Combined media payload exceeds the configured encoded byte limit."
        )
    return combined


def path_stat_signature(path: str | None) -> tuple[str, int | None, int | None] | None:
    if not path:
        return None
    try:
        stat_result = os.stat(path)
    except OSError:
        return (path, None, None)
    return (path, stat_result.st_mtime_ns, stat_result.st_size)


UNSET_INPUT = object()


def is_unresolved_linked_input(value: Any) -> bool:
    if value is UNSET_INPUT or value is None:
        return True
    if isinstance(value, (list, tuple)):
        return not value or all(item is None for item in value)
    return False


def fingerprint_digest(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def seed_fingerprint(seed: Any, *, default: int = -1) -> int:
    # ComfyUI passes omitted kwargs or placeholder lists such as `(None,)`
    # during pre-execution `fingerprint_inputs` when a scalar input is linked.
    if is_unresolved_linked_input(seed):
        return 0
    try:
        resolved = unwrap_optional_scalar("seed", seed, default)
    except InputNormalizationError:
        return time.monotonic_ns()
    if isinstance(resolved, bool) or resolved is None:
        return time.monotonic_ns()
    try:
        seed_value = int(resolved)
    except (TypeError, ValueError):
        return time.monotonic_ns()
    if seed_value < 0:
        return time.monotonic_ns()
    return seed_value
