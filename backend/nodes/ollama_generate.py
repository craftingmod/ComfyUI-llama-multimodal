from __future__ import annotations

import json
import time
from typing import Any

try:
    from comfy_api.v0_0_2 import io
except (
    ImportError
):  # pragma: no cover - compatibility with newer ComfyUI development builds
    from comfy_api.latest import io

from ..backends.ollama import chat
from ..core import (
    InputNormalizationError,
    normalize_images,
    resolve_ollama_options,
    unwrap_optional_scalar,
    unwrap_required_scalar,
)
from .common import UNSET_INPUT, is_unresolved_linked_input, seed_fingerprint
from .ollama_options import OptionsDictType


def _image_manifest(bundle, request_manifest=None) -> dict[str, Any]:
    images = []
    for item in bundle.items:
        entry = item.manifest()
        entry.pop("kind", None)
        images.append(entry)

    manifest: dict[str, Any] = {
        "image_count": len(images),
        "total_encoded_bytes": sum(len(item.payload) for item in bundle.items),
        "images": images,
    }
    if request_manifest is not None:
        manifest["request"] = {
            key: value
            for key, value in request_manifest.items()
            if key not in {"audio_transport", "media"}
        }
    return manifest


class OllamaImageListGenerateNode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="OllamaImageList_Generate",
            display_name="Ollama Generate (with images)",
            category="Ollama/images",
            description=(
                "Sends one stateless /api/chat request containing all normalized images. "
                "Original image dimensions and list order are preserved."
            ),
            is_input_list=True,
            not_idempotent=True,
            inputs=[
                io.String.Input(
                    "url",
                    default="http://127.0.0.1:11434",
                    tooltip="Ollama base URL. Only HTTP and HTTPS are accepted.",
                ),
                io.String.Input(
                    "model", default="", tooltip="Exact Ollama model name."
                ),
                io.String.Input(
                    "system",
                    default="",
                    multiline=True,
                    dynamic_prompts=False,
                    tooltip="System message sent without trimming or rewriting.",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    dynamic_prompts=False,
                    tooltip="User message sent without trimming or rewriting.",
                ),
                OptionsDictType.Input(
                    "options",
                    optional=True,
                    tooltip=(
                        "Preferred Ollama options dictionary. When connected, this takes "
                        "precedence over options_json, including when the dictionary is empty."
                    ),
                ),
                io.String.Input(
                    "options_json",
                    default="",
                    multiline=True,
                    advanced=True,
                    tooltip=(
                        "Advanced fallback for a manually written Ollama options JSON object. "
                        "Ignored when the options dictionary input is connected."
                    ),
                ),
                io.String.Input(
                    "format_json",
                    default="",
                    multiline=True,
                    advanced=True,
                    tooltip="Empty, the literal json, or a JSON Schema object.",
                ),
                io.Combo.Input(
                    "think",
                    options=["off", "on", "low", "medium", "high", "max"],
                    default="off",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "unload_after_response",
                    default=False,
                    label_on="Unload",
                    label_off="Use keep_alive",
                    advanced=True,
                    tooltip=(
                        "Unload the Ollama model immediately after the response is complete. "
                        "When enabled, this overrides keep_alive with 0."
                    ),
                ),
                io.String.Input("keep_alive", default="5m", advanced=True),
                io.Int.Input(
                    "timeout_seconds",
                    default=300,
                    min=1,
                    max=86_400,
                    step=1,
                    advanced=True,
                ),
                io.Boolean.Input(
                    "debug",
                    default=False,
                    advanced=True,
                    tooltip="Include a payload-free request manifest in the manifest output.",
                ),
                io.Image.Input(
                    "images",
                    optional=True,
                    tooltip="IMAGE single, batch, list, nested list, or ComfyUI data list.",
                ),
            ],
            outputs=[
                io.String.Output("response", display_name="response"),
                io.String.Output("thinking", display_name="thinking"),
                io.String.Output("raw_json", display_name="raw_json"),
                io.String.Output("metrics_json", display_name="metrics"),
                io.String.Output(
                    "image_manifest_json", display_name="image_manifest_json"
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(
        cls,
        options: Any = UNSET_INPUT,
        options_json: Any = "",
        **_kwargs: Any,
    ) -> int:
        try:
            resolved_options_json = str(
                unwrap_optional_scalar("options_json", options_json, "")
            )
            if is_unresolved_linked_input(options):
                if not resolved_options_json.strip():
                    return 0
                resolved_options = resolve_ollama_options(None, resolved_options_json)
            else:
                resolved_options = resolve_ollama_options(
                    unwrap_optional_scalar("options", options, None),
                    resolved_options_json,
                )
        except (InputNormalizationError, TypeError, ValueError):
            return time.monotonic_ns()
        seed_value = resolved_options.get("seed")
        if seed_value is None:
            return time.monotonic_ns()
        return seed_fingerprint(seed_value)

    @classmethod
    def execute(
        cls,
        url,
        model,
        system,
        prompt,
        options_json,
        format_json,
        think,
        unload_after_response,
        keep_alive,
        timeout_seconds,
        debug,
        images=None,
        options=None,
    ) -> io.NodeOutput:
        bundle = normalize_images(images)
        debug_enabled = bool(unwrap_optional_scalar("debug", debug, False))
        resolved_options = unwrap_optional_scalar("options", options, None)
        result = chat(
            url=str(unwrap_required_scalar("url", url)),
            model=str(unwrap_required_scalar("model", model)),
            system=str(unwrap_required_scalar("system", system)),
            prompt=str(unwrap_required_scalar("prompt", prompt)),
            media=bundle,
            options=resolved_options,
            options_json=str(unwrap_optional_scalar("options_json", options_json, "")),
            format_json=str(unwrap_optional_scalar("format_json", format_json, "")),
            think=str(unwrap_optional_scalar("think", think, "off")),
            keep_alive=str(unwrap_optional_scalar("keep_alive", keep_alive, "5m")),
            unload_after_response=bool(
                unwrap_optional_scalar(
                    "unload_after_response", unload_after_response, False
                )
            ),
            timeout_seconds=float(
                unwrap_optional_scalar("timeout_seconds", timeout_seconds, 300)
            ),
        )
        manifest = _image_manifest(
            bundle,
            result.request_manifest if debug_enabled else None,
        )
        return io.NodeOutput(
            result.response,
            result.thinking,
            json.dumps(result.raw, ensure_ascii=False, indent=2),
            json.dumps(result.metrics, ensure_ascii=False, indent=2),
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )
