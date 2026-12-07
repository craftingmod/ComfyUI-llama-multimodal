diff --git a/backend/backends/llama_cpp.py b/backend/backends/llama_cpp.py
index 4919b8e..dcaab0e 100644
--- a/backend/backends/llama_cpp.py
+++ b/backend/backends/llama_cpp.py
@@ -13,7 +13,11 @@ from threading import RLock
 from typing import Any
 
 from ..core import BackendError, InputNormalizationError, MediaBundle
-from ..llama_cpp.llama_cpp_session_cleanup import track_session, untrack_session
+from ..llama_cpp.llama_cpp_session_cleanup import (
+    current_prompt_epoch,
+    track_session,
+    untrack_session,
+)
 
 HANDLER_NAMES = (
     "auto",
@@ -294,6 +298,7 @@ class LlamaCppSession:
             chat_formatter_to_handler=native.chat_formatter_to_handler,
         )
         self._closed = False
+        self._closed_epoch: int | None = None
         self._execution_count = 0
         track_session(self)
 
@@ -301,9 +306,23 @@ class LlamaCppSession:
     def closed(self) -> bool:
         return self._closed
 
+    def _ensure_open(self) -> None:
+        if not self._closed:
+            return
+        if (
+            self._closed_epoch is not None
+            and self._closed_epoch != current_prompt_epoch()
+        ):
+            self._closed = False
+            self._closed_epoch = None
+            self._execution_count = 0
+            self._native_session.reset_count = 0
+            track_session(self)
+            return
+        raise BackendError("The Llama.cpp session has already been unloaded.")
+
     def generate(self, **request: Any) -> LlamaCppResult:
-        if self._closed:
-            raise BackendError("The Llama.cpp session has already been unloaded.")
+        self._ensure_open()
         reuse_kv_cache = request.pop("reuse_kv_cache", False)
         media_before_prompt = request.pop("media_before_prompt", False)
         if not isinstance(reuse_kv_cache, bool):
@@ -357,8 +376,7 @@ class LlamaCppSession:
         reuse_kv_cache: bool = False,
         media_before_prompt: bool = False,
     ) -> LlamaCppDecisionResult:
-        if self._closed:
-            raise BackendError("The Llama.cpp session has already been unloaded.")
+        self._ensure_open()
         if not isinstance(reuse_kv_cache, bool):
             raise InputNormalizationError("reuse_kv_cache must be a boolean.")
         if not isinstance(media_before_prompt, bool):
@@ -668,6 +686,7 @@ class LlamaCppSession:
             with _NATIVE_EXECUTION_LOCK:
                 self._native_session.close()
                 self._closed = True
+                self._closed_epoch = current_prompt_epoch()
         finally:
             untrack_session(self)
 
diff --git a/backend/backends/llama_cpp_server.py b/backend/backends/llama_cpp_server.py
index 5860901..f426d00 100644
--- a/backend/backends/llama_cpp_server.py
+++ b/backend/backends/llama_cpp_server.py
@@ -2,6 +2,7 @@ from __future__ import annotations
 
 import base64
 import json
+import logging
 import math
 import re
 import socket
@@ -14,7 +15,11 @@ from urllib.parse import SplitResult, urlsplit, urlunsplit
 from urllib.request import Request, urlopen
 
 from ..core import BackendError, InputNormalizationError, MediaBundle
-from ..llama_cpp.llama_cpp_session_cleanup import track_session, untrack_session
+from ..llama_cpp.llama_cpp_session_cleanup import (
+    current_prompt_epoch,
+    track_session,
+    untrack_session,
+)
 from .llama_cpp import (
     LlamaCppDecisionResult,
     LlamaCppResult,
@@ -23,6 +28,7 @@ from .llama_cpp import (
 )
 
 Transport = Callable[[str, str, bytes | None, float], tuple[int, bytes]]
+_logger = logging.getLogger(__name__)
 _BASE64_RUN = re.compile(
     r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{128,}={0,2}(?![A-Za-z0-9+/])"
 )
@@ -378,12 +384,27 @@ class LlamaCppServerSession:
         if not isinstance(model, str) or not model.strip():
             raise InputNormalizationError("model cannot be empty.")
 
+        self.url = url.strip()
+        self.model = model
+        self._api_key = api_key
+        self._transport = transport
+        self._verify_health()
+        self._closed = False
+        self._closed_epoch: int | None = None
+        self._active_epoch: int = current_prompt_epoch()
+        self._close_lock = Lock()
+        self._execution_count = 0
+        self._decision_token_ids: dict[str, int] = {}
+        self._decision_vocab_size: int | None = None
+        track_session(self)
+
+    def _verify_health(self) -> None:
         health_body = _request(
-            url=_endpoint_url(url, "/health"),
+            url=_endpoint_url(self.url, "/health"),
             method="GET",
             timeout_seconds=10.0,
-            api_key=api_key,
-            transport=transport,
+            api_key=self._api_key,
+            transport=self._transport,
         )
         try:
             health = json.loads(health_body.decode("utf-8"))
@@ -398,16 +419,29 @@ class LlamaCppServerSession:
                 f"received {_redact_text(str(status))!r}."
             )
 
-        self.url = url.strip()
-        self.model = model
-        self._api_key = api_key
-        self._transport = transport
-        self._closed = False
-        self._close_lock = Lock()
-        self._execution_count = 0
-        self._decision_token_ids: dict[str, int] = {}
-        self._decision_vocab_size: int | None = None
-        track_session(self)
+    def _ensure_open(self) -> None:
+        prompt_epoch = current_prompt_epoch()
+        if not self._closed:
+            if self._active_epoch != prompt_epoch:
+                self._verify_health()
+                self._active_epoch = prompt_epoch
+                self._decision_token_ids.clear()
+                self._decision_vocab_size = None
+                track_session(self)
+            return
+        if self._closed_epoch is not None and self._closed_epoch != prompt_epoch:
+            self._verify_health()
+            self._closed = False
+            self._closed_epoch = None
+            self._active_epoch = prompt_epoch
+            self._execution_count = 0
+            self._decision_token_ids.clear()
+            self._decision_vocab_size = None
+            track_session(self)
+            return
+        raise BackendError(
+            "The llama.cpp server session has already been unloaded."
+        )
 
     @property
     def closed(self) -> bool:
@@ -426,10 +460,7 @@ class LlamaCppServerSession:
         reuse_kv_cache: bool | None = None,
         media_before_prompt: bool = False,
     ) -> LlamaCppResult:
-        if self._closed:
-            raise BackendError(
-                "The llama.cpp server session has already been unloaded."
-            )
+        self._ensure_open()
         if not self.model.strip():
             raise InputNormalizationError("model cannot be empty.")
         if max_tokens <= 0:
@@ -561,10 +592,7 @@ class LlamaCppServerSession:
         reuse_kv_cache: bool | None = None,
         media_before_prompt: bool = False,
     ) -> LlamaCppDecisionResult:
-        if self._closed:
-            raise BackendError(
-                "The llama.cpp server session has already been unloaded."
-            )
+        self._ensure_open()
         media = media or MediaBundle()
         if reuse_kv_cache is not None and not isinstance(reuse_kv_cache, bool):
             raise InputNormalizationError("reuse_kv_cache must be a boolean.")
@@ -894,10 +922,7 @@ class LlamaCppServerSession:
         question: Mapping[str, Any],
         media: MediaBundle | None = None,
     ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
-        if self._closed:
-            raise BackendError(
-                "The llama.cpp server session has already been unloaded."
-            )
+        self._ensure_open()
         if not isinstance(state, str):
             raise InputNormalizationError("state must be a string.")
         question = normalize_systemone_question(question)
@@ -1129,6 +1154,7 @@ class LlamaCppServerSession:
                 track_session(self)
                 raise
             self._closed = True
+            self._closed_epoch = current_prompt_epoch()
             untrack_session(self)
 
 
@@ -1143,6 +1169,17 @@ class OwnedLlamaCppServerSession(LlamaCppServerSession):
         api_key: str | None = None,
         process: _ClosableProcess,
         cleanup: Callable[[], None] | None = None,
+        reopen: Callable[
+            [],
+            tuple[
+                str,
+                str,
+                str | None,
+                _ClosableProcess,
+                Callable[[], None] | None,
+            ],
+        ]
+        | None = None,
         transport: Transport | None = None,
     ) -> None:
         if not callable(getattr(process, "close", None)):
@@ -1150,8 +1187,72 @@ class OwnedLlamaCppServerSession(LlamaCppServerSession):
         self._process = process
         self._process_closed = False
         self._cleanup = cleanup
+        self._reopen = reopen
         super().__init__(url=url, model=model, api_key=api_key, transport=transport)
 
+    def _ensure_open(self) -> None:
+        prompt_epoch = current_prompt_epoch()
+        is_alive = getattr(self._process, "is_alive", None)
+        process_dead = callable(is_alive) and not is_alive()
+        if not self._closed and not process_dead:
+            return
+        prior_epoch = self._closed_epoch if self._closed else self._active_epoch
+        if (
+            self._reopen is not None
+            and prior_epoch is not None
+            and prior_epoch != prompt_epoch
+        ):
+            with self._close_lock:
+                is_alive_locked = getattr(self._process, "is_alive", None)
+                process_dead_locked = callable(is_alive_locked) and not is_alive_locked()
+                if not self._closed and not process_dead_locked:
+                    return
+                if not self._process_closed:
+                    try:
+                        self._process.close()
+                    except Exception:
+                        pass
+                    self._process_closed = True
+                if self._cleanup is not None:
+                    try:
+                        self._cleanup()
+                    finally:
+                        self._cleanup = None
+                self._closed = True
+                self._closed_epoch = prior_epoch
+                _logger.debug(
+                    "[llama-cache] OwnedLlamaCppServerSession reopening server "
+                    "(prior_epoch=%s, current_epoch=%s)",
+                    prior_epoch,
+                    prompt_epoch,
+                )
+                url, model, api_key, process, cleanup = self._reopen()
+                if not callable(getattr(process, "close", None)):
+                    raise InputNormalizationError(
+                        "process must provide a close() method."
+                    )
+                self.url = url
+                self.model = model
+                self._api_key = api_key
+                self._process = process
+                self._process_closed = False
+                self._cleanup = cleanup
+                self._closed = False
+                self._closed_epoch = None
+                self._active_epoch = prompt_epoch
+                self._execution_count = 0
+                self._decision_token_ids.clear()
+                self._decision_vocab_size = None
+                track_session(self)
+                return
+        if not self._closed and process_dead:
+            raise BackendError(
+                "The workflow-owned llama.cpp server process exited unexpectedly."
+            )
+        raise BackendError(
+            "The llama.cpp server session has already been unloaded."
+        )
+
     def close(self) -> None:
         with self._close_lock:
             if self._closed:
@@ -1167,12 +1268,60 @@ class OwnedLlamaCppServerSession(LlamaCppServerSession):
                 track_session(self)
                 raise
             self._closed = True
+            self._closed_epoch = current_prompt_epoch()
             untrack_session(self)
 
 
+def probe_server_model_signature(
+    *,
+    url: str,
+    model: str,
+    api_key: str | None = None,
+    timeout_seconds: float = 2.0,
+    transport: Transport | None = None,
+) -> str:
+    if not isinstance(model, str) or not model.strip():
+        raise InputNormalizationError("model cannot be empty.")
+    response_body = _request(
+        url=_endpoint_url(url, "/v1/models"),
+        method="GET",
+        timeout_seconds=timeout_seconds,
+        api_key=api_key,
+        transport=transport,
+    )
+    try:
+        response = json.loads(response_body.decode("utf-8"))
+    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
+        raise BackendError(
+            "llama.cpp server returned an invalid model-info response."
+        ) from exc
+    models = response.get("data") if isinstance(response, dict) else None
+    if not isinstance(models, list) or not models:
+        raise BackendError(
+            "llama.cpp server model-info response did not contain a data array."
+        )
+    matching = [
+        item for item in models if isinstance(item, dict) and item.get("id") == model
+    ]
+    if len(matching) == 1:
+        entry = matching[0]
+    elif not matching and len(models) == 1 and isinstance(models[0], dict):
+        entry = models[0]
+    else:
+        raise BackendError(
+            "llama.cpp server model-info response did not identify the model unambiguously."
+        )
+    return json.dumps(
+        {"id": entry.get("id"), "meta": entry.get("meta")},
+        sort_keys=True,
+        separators=(",", ":"),
+    )
+
+
 __all__ = [
     "LlamaCppServerSession",
     "OwnedLlamaCppServerSession",
     "list_server_models",
     "parse_models_response",
+    "probe_server_model_signature",
 ]
diff --git a/backend/extension.py b/backend/extension.py
index b4a733a..3090654 100644
--- a/backend/extension.py
+++ b/backend/extension.py
@@ -12,7 +12,10 @@ from .llama_cpp.llama_cpp_runtime import (
     initialize_llama_cpp_runtime,
     register_runtime_routes,
 )
-from .llama_cpp.llama_cpp_session_cleanup import close_tracked_sessions
+from .llama_cpp.llama_cpp_session_cleanup import (
+    advance_prompt_epoch,
+    close_tracked_sessions,
+)
 from .nodes import (
     ClipImageListGenerateNode,
     JinjaChatTemplatePresetNode,
@@ -69,8 +72,12 @@ class LlamaCppSessionCleanupProvider(Caching.CacheProvider):
     def should_cache(self, _context, _value=None) -> bool:
         return False
 
+    def on_prompt_start(self, _prompt_id: str) -> None:
+        advance_prompt_epoch()
+
     def on_prompt_end(self, _prompt_id: str) -> None:
         close_tracked_sessions()
+        advance_prompt_epoch()
 
 
 class OllamaImageListExtension(ComfyExtension):
diff --git a/backend/llama_cpp/llama_cpp_runtime.py b/backend/llama_cpp/llama_cpp_runtime.py
index 8c73d50..5e846c5 100644
--- a/backend/llama_cpp/llama_cpp_runtime.py
+++ b/backend/llama_cpp/llama_cpp_runtime.py
@@ -110,6 +110,9 @@ class OwnedLlamaServer:
     url: str
     _process: ScopedProcess
 
+    def is_alive(self) -> bool:
+        return self._process.poll() is None
+
     def close(self) -> None:
         self._process.close(graceful_timeout=_SUPERVISOR_SHUTDOWN_TIMEOUT_SECONDS)
 
diff --git a/backend/llama_cpp/llama_cpp_session_cleanup.py b/backend/llama_cpp/llama_cpp_session_cleanup.py
index 2397517..f359d11 100644
--- a/backend/llama_cpp/llama_cpp_session_cleanup.py
+++ b/backend/llama_cpp/llama_cpp_session_cleanup.py
@@ -13,6 +13,19 @@ class _ClosableSession(Protocol):
 _logger = logging.getLogger(__name__)
 _sessions: set[_ClosableSession] = set()
 _sessions_lock = RLock()
+_prompt_epoch = 0
+
+
+def current_prompt_epoch() -> int:
+    with _sessions_lock:
+        return _prompt_epoch
+
+
+def advance_prompt_epoch() -> int:
+    global _prompt_epoch
+    with _sessions_lock:
+        _prompt_epoch += 1
+        return _prompt_epoch
 
 
 def track_session(session: _ClosableSession) -> None:
@@ -40,7 +53,9 @@ atexit.register(close_tracked_sessions)
 
 
 __all__ = [
+    "advance_prompt_epoch",
     "close_tracked_sessions",
+    "current_prompt_epoch",
     "track_session",
     "untrack_session",
 ]
diff --git a/backend/nodes/common.py b/backend/nodes/common.py
index d05d02e..7fef98c 100644
--- a/backend/nodes/common.py
+++ b/backend/nodes/common.py
@@ -1,8 +1,18 @@
 from __future__ import annotations
 
+import hashlib
+import json
+import os
+import time
 from typing import Any
 
-from ..core import DEFAULT_MEDIA_LIMITS, InputNormalizationError, MediaBundle, MediaItem
+from ..core import (
+    DEFAULT_MEDIA_LIMITS,
+    InputNormalizationError,
+    MediaBundle,
+    MediaItem,
+    unwrap_optional_scalar,
+)
 
 
 def collect_bundles(values: Any) -> MediaBundle:
@@ -50,3 +60,54 @@ def combine_bundles(*bundles: MediaBundle) -> MediaBundle:
             "Combined media payload exceeds the configured encoded byte limit."
         )
     return combined
+
+
+def path_stat_signature(path: str | None) -> tuple[str, int | None, int | None] | None:
+    if not path:
+        return None
+    try:
+        stat_result = os.stat(path)
+    except OSError:
+        return (path, None, None)
+    return (path, stat_result.st_mtime_ns, stat_result.st_size)
+
+
+UNSET_INPUT = object()
+
+
+def is_unresolved_linked_input(value: Any) -> bool:
+    if value is UNSET_INPUT or value is None:
+        return True
+    if isinstance(value, (list, tuple)):
+        return not value or all(item is None for item in value)
+    return False
+
+
+def fingerprint_digest(payload: Any) -> str:
+    encoded = json.dumps(
+        payload,
+        ensure_ascii=False,
+        separators=(",", ":"),
+        default=str,
+    ).encode("utf-8")
+    return hashlib.sha256(encoded).hexdigest()
+
+
+def seed_fingerprint(seed: Any, *, default: int = -1) -> int:
+    # ComfyUI passes omitted kwargs or placeholder lists such as `(None,)`
+    # during pre-execution `fingerprint_inputs` when a scalar input is linked.
+    if is_unresolved_linked_input(seed):
+        return 0
+    try:
+        resolved = unwrap_optional_scalar("seed", seed, default)
+    except InputNormalizationError:
+        return time.monotonic_ns()
+    if isinstance(resolved, bool) or resolved is None:
+        return time.monotonic_ns()
+    try:
+        seed_value = int(resolved)
+    except (TypeError, ValueError):
+        return time.monotonic_ns()
+    if seed_value < 0:
+        return time.monotonic_ns()
+    return seed_value
diff --git a/backend/nodes/llama_cpp_compact.py b/backend/nodes/llama_cpp_compact.py
index 02a066b..950d886 100644
--- a/backend/nodes/llama_cpp_compact.py
+++ b/backend/nodes/llama_cpp_compact.py
@@ -28,13 +28,16 @@ from ..core import (
     unwrap_optional_scalar,
     unwrap_required_scalar,
 )
+from .common import UNSET_INPUT, fingerprint_digest, seed_fingerprint
 from .llama_cpp_diagnostics import LlamaCppMediaDiagnosticsType
 from .llama_cpp_generate import (
     NO_DRAFT_OPTION,
     NO_MMPROJ_OPTION,
     NO_MODEL_OPTION,
+    _gguf_inputs_fingerprint,
     _gguf_options,
     _resolve_gguf_selection,
+    _resolve_gguf_signature,
 )
 from .llama_cpp_ngram_speculative import normalize_ngram_speculative
 from .llama_cpp_prefill import (
@@ -996,6 +999,16 @@ class LlamaCppNativeSpeculativeConfigNode(io.ComfyNode):
             is_experimental=True,
         )
 
+    @classmethod
+    def fingerprint_inputs(
+        cls, draft_model: Any = None, **_kwargs: Any
+    ) -> str:
+        return fingerprint_digest(
+            _resolve_gguf_signature(
+                draft_model, label="draft model GGUF", required=False
+            )
+        )
+
     @classmethod
     def execute(
         cls,
@@ -1608,6 +1621,26 @@ class _LlamaCppGenerateNodeBase(io.ComfyNode):
     outputs_as_lists = False
     sequential = False
 
+    @classmethod
+    def fingerprint_inputs(
+        cls,
+        model_path: Any = None,
+        mmproj_path: Any = None,
+        seed: Any = UNSET_INPUT,
+        speculative: Any = None,
+        **_kwargs: Any,
+    ) -> str:
+        return fingerprint_digest(
+            (
+                seed_fingerprint(seed),
+                _gguf_inputs_fingerprint(
+                    model_path=model_path,
+                    mmproj_path=mmproj_path,
+                    speculative=speculative,
+                ),
+            )
+        )
+
     @classmethod
     def execute(
         cls,
diff --git a/backend/nodes/llama_cpp_decision.py b/backend/nodes/llama_cpp_decision.py
index 93144ab..afe4208 100644
--- a/backend/nodes/llama_cpp_decision.py
+++ b/backend/nodes/llama_cpp_decision.py
@@ -22,6 +22,7 @@ from ..core import (
     unwrap_optional_scalar,
     unwrap_required_scalar,
 )
+from .common import UNSET_INPUT, seed_fingerprint
 from .llama_cpp_compact import (
     BASE_CATEGORY,
     LlamaCppModelProfileType,
@@ -627,6 +628,10 @@ class LlamaCppDecideSessionNode(io.ComfyNode):
             outputs=_decision_outputs(),
         )
 
+    @classmethod
+    def fingerprint_inputs(cls, seed: Any = UNSET_INPUT, **_kwargs: Any) -> int:
+        return seed_fingerprint(seed)
+
     @classmethod
     def execute(
         cls,
@@ -967,6 +972,10 @@ class LlamaCppDecideMediaSequentialNode(io.ComfyNode):
             outputs=_decision_outputs(is_output_list=True),
         )
 
+    @classmethod
+    def fingerprint_inputs(cls, seed: Any = UNSET_INPUT, **_kwargs: Any) -> int:
+        return seed_fingerprint(seed)
+
     @classmethod
     def execute(
         cls,
@@ -1041,6 +1050,10 @@ class LlamaCppDecidePromptSequentialNode(io.ComfyNode):
             outputs=_decision_outputs(is_output_list=True),
         )
 
+    @classmethod
+    def fingerprint_inputs(cls, seed: Any = UNSET_INPUT, **_kwargs: Any) -> int:
+        return seed_fingerprint(seed)
+
     @classmethod
     def execute(
         cls,
diff --git a/backend/nodes/llama_cpp_generate.py b/backend/nodes/llama_cpp_generate.py
index 16baa75..358e949 100644
--- a/backend/nodes/llama_cpp_generate.py
+++ b/backend/nodes/llama_cpp_generate.py
@@ -18,6 +18,12 @@ from ..core import (
     unwrap_required_scalar,
 )
 from ..llm_model_paths import get_llm_model_directories
+from .common import (
+    UNSET_INPUT,
+    fingerprint_digest,
+    path_stat_signature,
+    seed_fingerprint,
+)
 from .llama_cpp_diagnostics import LlamaCppMediaDiagnosticsType
 from .llama_cpp_ngram_speculative import LlamaCppNGramSpeculativeType
 from .llama_cpp_runtime import LlamaCppGemma4RuntimeType, normalize_gemma4_runtime
@@ -86,6 +92,52 @@ def _resolve_gguf_selection(selection: str, *, label: str, required: bool) -> st
         ) from exc
 
 
+def _resolve_gguf_signature(selection: Any, *, label: str, required: bool) -> Any:
+    try:
+        resolved_selection = unwrap_optional_scalar(
+            label, selection, NO_MODEL_OPTION if required else NO_MMPROJ_OPTION
+        )
+        if resolved_selection is None:
+            return None
+        resolved_path = _resolve_gguf_selection(
+            str(resolved_selection), label=label, required=required
+        )
+    except (InputNormalizationError, TypeError, ValueError):
+        return (label, str(selection), "unresolved")
+    return path_stat_signature(resolved_path)
+
+
+def _gguf_inputs_fingerprint(
+    *,
+    model_path: Any = None,
+    mmproj_path: Any = None,
+    draft_model: Any = None,
+    speculative: Any = None,
+) -> str:
+    draft_selection = draft_model
+    if draft_selection is None and speculative is not None:
+        try:
+            speculative_value = unwrap_optional_scalar("speculative", speculative, None)
+        except InputNormalizationError:
+            speculative_value = None
+        if isinstance(speculative_value, dict):
+            if speculative_value.get("kind") == "native":
+                config = speculative_value.get("config")
+                if isinstance(config, dict):
+                    draft_selection = config.get("draft_model")
+            elif "draft_model" in speculative_value:
+                draft_selection = speculative_value.get("draft_model")
+    return fingerprint_digest(
+        (
+            _resolve_gguf_signature(model_path, label="model GGUF", required=True),
+            _resolve_gguf_signature(mmproj_path, label="mmproj GGUF", required=False),
+            _resolve_gguf_signature(
+                draft_selection, label="draft model GGUF", required=False
+            ),
+        )
+    )
+
+
 def _resolve_sampling_values(
     *,
     temperature,
@@ -155,6 +207,26 @@ class LlamaCppImageListGenerateNode(io.ComfyNode):
     def _prepare_backend_execution(cls) -> dict[str, object]:
         return {}
 
+    @classmethod
+    def fingerprint_inputs(
+        cls,
+        model_path: Any = None,
+        mmproj_path: Any = None,
+        seed: Any = UNSET_INPUT,
+        draft_model: Any = None,
+        **_kwargs: Any,
+    ) -> str:
+        return fingerprint_digest(
+            (
+                seed_fingerprint(seed),
+                _gguf_inputs_fingerprint(
+                    model_path=model_path,
+                    mmproj_path=mmproj_path,
+                    draft_model=draft_model,
+                ),
+            )
+        )
+
     @classmethod
     def define_schema(cls) -> io.Schema:
         model_options, mmproj_options = _gguf_options()
diff --git a/backend/nodes/llama_cpp_session.py b/backend/nodes/llama_cpp_session.py
index 28e57e6..40b6123 100644
--- a/backend/nodes/llama_cpp_session.py
+++ b/backend/nodes/llama_cpp_session.py
@@ -1,6 +1,7 @@
 from __future__ import annotations
 
 import json
+import logging
 import secrets
 import subprocess
 import tempfile
@@ -18,8 +19,10 @@ from ..backends.llama_cpp_server import (
     LlamaCppServerSession,
     OwnedLlamaCppServerSession,
     list_server_models,
+    probe_server_model_signature,
 )
 from ..core import (
+    BackendError,
     InputNormalizationError,
     normalize_media,
     unwrap_optional_scalar,
@@ -45,9 +48,16 @@ from .llama_cpp_compact import (
     normalize_compact_speculative,
     normalize_reasoning_config,
 )
+from .common import (
+    UNSET_INPUT,
+    fingerprint_digest,
+    path_stat_signature,
+    seed_fingerprint,
+)
 from .llama_cpp_diagnostics import LlamaCppMediaDiagnosticsType
 from .llama_cpp_generate import (
     NO_MMPROJ_OPTION,
+    _gguf_inputs_fingerprint,
     _gguf_options,
     _resolve_gguf_selection,
 )
@@ -57,6 +67,7 @@ from .llama_cpp_prefill import (
 )
 
 LlamaCppSessionType = io.Custom("OLLAMA_IMAGE_LIST_LLAMA_CPP_SESSION")
+_logger = logging.getLogger(__name__)
 
 
 def _session_generate_inputs() -> list[Any]:
@@ -439,8 +450,27 @@ class LlamaCppConnectSessionNode(io.ComfyNode):
         )
 
     @classmethod
-    def fingerprint_inputs(cls, **_kwargs: Any) -> int:
-        return time.monotonic_ns()
+    def fingerprint_inputs(
+        cls,
+        url: Any = "",
+        model: Any = "",
+        api_key: Any = "",
+        **_kwargs: Any,
+    ) -> str:
+        try:
+            resolved_url = str(unwrap_optional_scalar("url", url, ""))
+            resolved_model = str(unwrap_optional_scalar("model", model, ""))
+            resolved_api_key = str(unwrap_optional_scalar("api_key", api_key, ""))
+            model_signature = probe_server_model_signature(
+                url=resolved_url,
+                model=resolved_model,
+                api_key=resolved_api_key or None,
+            )
+            return fingerprint_digest(
+                (resolved_url, resolved_model, resolved_api_key, model_signature)
+            )
+        except (BackendError, InputNormalizationError, TypeError, ValueError):
+            return str(time.monotonic_ns())
 
     @classmethod
     def validate_inputs(cls, available_models: str) -> bool:
@@ -520,8 +550,18 @@ class LlamaCppCreateSessionNode(io.ComfyNode):
         )
 
     @classmethod
-    def fingerprint_inputs(cls, **_kwargs: Any) -> int:
-        return time.monotonic_ns()
+    def fingerprint_inputs(
+        cls,
+        model_path: Any = None,
+        mmproj_path: Any = None,
+        speculative: Any = None,
+        **_kwargs: Any,
+    ) -> str:
+        return _gguf_inputs_fingerprint(
+            model_path=model_path,
+            mmproj_path=mmproj_path,
+            speculative=speculative,
+        )
 
     @classmethod
     def execute(cls, **values: Any) -> io.NodeOutput:
@@ -538,6 +578,50 @@ class LlamaCppCreateSessionNode(io.ComfyNode):
         return io.NodeOutput(LlamaCppSession(**configuration))
 
 
+def _launch_owned_runtime_server(
+    executable: str,
+    arguments: list[str],
+    *,
+    internal: bool,
+    custom_chat_template: str | None,
+    fallback_model: str,
+) -> tuple[str, str, str, Any, Any]:
+    api_key = secrets.token_urlsafe(32)
+    launch_arguments = list(arguments)
+    template_path: Path | None = None
+    if custom_chat_template:
+        with tempfile.NamedTemporaryFile(
+            mode="w",
+            encoding="utf-8",
+            suffix=".jinja",
+            delete=False,
+        ) as template_file:
+            template_file.write(custom_chat_template)
+            template_path = Path(template_file.name)
+        launch_arguments.extend(("--jinja", "--chat-template-file", str(template_path)))
+
+    def cleanup_template() -> None:
+        if template_path is not None:
+            template_path.unlink(missing_ok=True)
+
+    process = None
+    try:
+        process = start_owned_llama_server(
+            executable, launch_arguments, internal=internal, api_key=api_key
+        )
+        models = list_server_models(url=process.url, api_key=api_key)
+        if len(models) != 1:
+            raise RuntimeError(
+                "The workflow-owned llama.cpp server must report exactly one model."
+            )
+    except BaseException:
+        if process is not None:
+            process.close()
+        cleanup_template()
+        raise
+    return process.url, models[0] or fallback_model, api_key, process, cleanup_template
+
+
 class LlamaCppCreateRuntimeSessionNode(io.ComfyNode):
     @classmethod
     def define_schema(cls) -> io.Schema:
@@ -584,11 +668,34 @@ class LlamaCppCreateRuntimeSessionNode(io.ComfyNode):
         )
 
     @classmethod
-    def fingerprint_inputs(cls, **_kwargs: Any) -> int:
-        return time.monotonic_ns()
+    def fingerprint_inputs(
+        cls,
+        model_path: Any = None,
+        mmproj_path: Any = None,
+        speculative: Any = None,
+        **_kwargs: Any,
+    ) -> str:
+        executable, source = _resolve_llama_executable()
+        digest = fingerprint_digest(
+            (
+                _gguf_inputs_fingerprint(
+                    model_path=model_path,
+                    mmproj_path=mmproj_path,
+                    speculative=speculative,
+                ),
+                source,
+                path_stat_signature(executable),
+            )
+        )
+        _logger.debug(
+            "[llama-cache] CreateRuntimeSession.fingerprint_inputs -> %s",
+            digest[:12],
+        )
+        return digest
 
     @classmethod
     def execute(cls, **values: Any) -> io.NodeOutput:
+        _logger.debug("[llama-cache] CreateRuntimeSession.execute() starting server")
         executable, source = _resolve_llama_executable()
         if executable is None:
             raise RuntimeError(
@@ -603,51 +710,34 @@ class LlamaCppCreateRuntimeSessionNode(io.ComfyNode):
                 executable, internal=internal
             ),
         )
-        api_key = secrets.token_urlsafe(32)
-        template_path: Path | None = None
-        if custom_chat_template:
-            with tempfile.NamedTemporaryFile(
-                mode="w",
-                encoding="utf-8",
-                suffix=".jinja",
-                delete=False,
-            ) as template_file:
-                template_file.write(custom_chat_template)
-                template_path = Path(template_file.name)
-            arguments.extend(("--jinja", "--chat-template-file", str(template_path)))
-
-        def cleanup_template() -> None:
-            if template_path is not None:
-                template_path.unlink(missing_ok=True)
-
-        process = None
-        try:
-            process = start_owned_llama_server(
-                executable, arguments, internal=internal, api_key=api_key
+        url, loaded_model, api_key, process, cleanup_template = (
+            _launch_owned_runtime_server(
+                executable,
+                arguments,
+                internal=internal,
+                custom_chat_template=custom_chat_template,
+                fallback_model=model,
             )
+        )
+        try:
             session = OwnedLlamaCppServerSession(
-                url=process.url,
-                model=model,
+                url=url,
+                model=loaded_model,
                 api_key=api_key,
                 process=process,
                 cleanup=cleanup_template,
+                reopen=lambda: _launch_owned_runtime_server(
+                    executable,
+                    arguments,
+                    internal=internal,
+                    custom_chat_template=custom_chat_template,
+                    fallback_model=model,
+                ),
             )
         except BaseException:
-            if process is not None:
-                process.close()
+            process.close()
             cleanup_template()
             raise
-
-        try:
-            models = list_server_models(url=process.url, api_key=api_key)
-            if len(models) != 1:
-                raise RuntimeError(
-                    "The workflow-owned llama.cpp server must report exactly one model."
-                )
-            session.model = models[0]
-        except BaseException:
-            session.close()
-            raise
         return io.NodeOutput(session)
 
 
@@ -668,6 +758,16 @@ class LlamaCppSessionGenerateNode(io.ComfyNode):
             outputs=_session_generate_outputs(),
         )
 
+    @classmethod
+    def fingerprint_inputs(cls, seed: Any = UNSET_INPUT, **_kwargs: Any) -> int:
+        result = seed_fingerprint(seed)
+        _logger.debug(
+            "[llama-cache] Generate.fingerprint_inputs(seed=%s) -> %s",
+            "<linked>" if seed is UNSET_INPUT else repr(seed),
+            result,
+        )
+        return result
+
     @classmethod
     def execute(
         cls,
@@ -684,6 +784,7 @@ class LlamaCppSessionGenerateNode(io.ComfyNode):
         session_unload: Any = False,
         model_profile: Any = None,
     ) -> io.NodeOutput:
+        _logger.debug("[llama-cache] Generate.execute() running")
         resolved_session = unwrap_required_scalar("session", session)
         if not isinstance(resolved_session, (LlamaCppSession, LlamaCppServerSession)):
             raise TypeError(
@@ -748,6 +849,16 @@ class LlamaCppSessionSequentialGenerateNode(io.ComfyNode):
             outputs=_session_generate_outputs(is_output_list=True),
         )
 
+    @classmethod
+    def fingerprint_inputs(cls, seed: Any = UNSET_INPUT, **_kwargs: Any) -> int:
+        result = seed_fingerprint(seed)
+        _logger.debug(
+            "[llama-cache] Generate.fingerprint_inputs(seed=%s) -> %s",
+            "<linked>" if seed is UNSET_INPUT else repr(seed),
+            result,
+        )
+        return result
+
     @classmethod
     def execute(
         cls,
@@ -764,6 +875,7 @@ class LlamaCppSessionSequentialGenerateNode(io.ComfyNode):
         session_unload: Any = False,
         model_profile: Any = None,
     ) -> io.NodeOutput:
+        _logger.debug("[llama-cache] Generate.execute() running")
         resolved_session = unwrap_required_scalar("session", session)
         if not isinstance(resolved_session, (LlamaCppSession, LlamaCppServerSession)):
             raise TypeError(
@@ -834,6 +946,10 @@ class LlamaCppSessionPromptSequentialGenerateNode(io.ComfyNode):
             outputs=_session_generate_outputs(is_output_list=True),
         )
 
+    @classmethod
+    def fingerprint_inputs(cls, seed: Any = UNSET_INPUT, **_kwargs: Any) -> int:
+        return seed_fingerprint(seed)
+
     @classmethod
     def execute(
         cls,
diff --git a/backend/nodes/ollama_generate.py b/backend/nodes/ollama_generate.py
index 10090bb..b73dc22 100644
--- a/backend/nodes/ollama_generate.py
+++ b/backend/nodes/ollama_generate.py
@@ -1,6 +1,7 @@
 from __future__ import annotations
 
 import json
+import time
 from typing import Any
 
 try:
@@ -11,7 +12,14 @@ except (
     from comfy_api.latest import io
 
 from ..backends.ollama import chat
-from ..core import normalize_images, unwrap_optional_scalar, unwrap_required_scalar
+from ..core import (
+    InputNormalizationError,
+    normalize_images,
+    resolve_ollama_options,
+    unwrap_optional_scalar,
+    unwrap_required_scalar,
+)
+from .common import UNSET_INPUT, is_unresolved_linked_input, seed_fingerprint
 from .ollama_options import OptionsDictType
 
 
@@ -146,6 +154,33 @@ class OllamaImageListGenerateNode(io.ComfyNode):
             ],
         )
 
+    @classmethod
+    def fingerprint_inputs(
+        cls,
+        options: Any = UNSET_INPUT,
+        options_json: Any = "",
+        **_kwargs: Any,
+    ) -> int:
+        try:
+            resolved_options_json = str(
+                unwrap_optional_scalar("options_json", options_json, "")
+            )
+            if is_unresolved_linked_input(options):
+                if not resolved_options_json.strip():
+                    return 0
+                resolved_options = resolve_ollama_options(None, resolved_options_json)
+            else:
+                resolved_options = resolve_ollama_options(
+                    unwrap_optional_scalar("options", options, None),
+                    resolved_options_json,
+                )
+        except (InputNormalizationError, TypeError, ValueError):
+            return time.monotonic_ns()
+        seed_value = resolved_options.get("seed")
+        if seed_value is None:
+            return time.monotonic_ns()
+        return seed_fingerprint(seed_value)
+
     @classmethod
     def execute(
         cls,
diff --git a/backend/nodes/ollama_options.py b/backend/nodes/ollama_options.py
index bfbf44c..6d95929 100644
--- a/backend/nodes/ollama_options.py
+++ b/backend/nodes/ollama_options.py
@@ -1,6 +1,8 @@
 from __future__ import annotations
 
 import json
+import time
+from typing import Any
 
 try:
     from comfy_api.v0_0_2 import io
@@ -10,6 +12,7 @@ except (
     from comfy_api.latest import io
 
 from ..core import build_ollama_options
+from .common import UNSET_INPUT, is_unresolved_linked_input, seed_fingerprint
 
 OptionsDictType = io.Custom("DICT")
 _MAX_INT = 2_147_483_647
@@ -152,6 +155,19 @@ class OllamaImageListOptionsNode(io.ComfyNode):
             ],
         )
 
+    @classmethod
+    def fingerprint_inputs(
+        cls,
+        use_seed: Any = UNSET_INPUT,
+        seed: Any = UNSET_INPUT,
+        **_kwargs: Any,
+    ) -> int:
+        if is_unresolved_linked_input(use_seed):
+            return 0
+        if not bool(use_seed):
+            return time.monotonic_ns()
+        return seed_fingerprint(seed)
+
     @classmethod
     def execute(
         cls,
diff --git a/tests/backend/test_extension_registration.py b/tests/backend/test_extension_registration.py
index e98259b..09a3a26 100644
--- a/tests/backend/test_extension_registration.py
+++ b/tests/backend/test_extension_registration.py
@@ -2944,3 +2944,440 @@ def test_v061_legacy_nodes_keep_contract_outputs_and_deprecation(monkeypatch):
         " to=self<|message|>Think<|eom|>"
         "<|start|>assistant to=user<|message|>Answer<|eot|>"
     ) == ("Answer", "Think", "", True)
+
+
+def test_node_caching_fingerprints_respect_seed_and_model_files(monkeypatch, tmp_path):
+    install_comfy_api_stub(monkeypatch)
+    for module_name in tuple(sys.modules):
+        if module_name == "backend.nodes" or module_name.startswith("backend.nodes."):
+            monkeypatch.delitem(sys.modules, module_name)
+
+    model_file = tmp_path / "model.gguf"
+    mmproj_file = tmp_path / "mmproj.gguf"
+    draft_file = tmp_path / "draft.gguf"
+    llama_bin = tmp_path / "llama"
+    model_file.write_bytes(b"GGUF-model-v1")
+    mmproj_file.write_bytes(b"GGUF-mmproj-v1")
+    draft_file.write_bytes(b"GGUF-draft-v1")
+    llama_bin.write_bytes(b"binary-v1")
+
+    folder_paths_stub = SimpleNamespace(
+        folder_names_and_paths={},
+        get_folder_paths=lambda _name: [str(tmp_path)],
+        get_filename_list=lambda _name: [model_file.name, mmproj_file.name, draft_file.name],
+        get_full_path_or_raise=lambda _name, name: str(tmp_path / name),
+    )
+    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths_stub)
+
+    session_module = importlib.import_module("backend.nodes.llama_cpp_session")
+    decision_module = importlib.import_module("backend.nodes.llama_cpp_decision")
+    compact_module = importlib.import_module("backend.nodes.llama_cpp_compact")
+    generate_module = importlib.import_module("backend.nodes.llama_cpp_generate")
+    ollama_module = importlib.import_module("backend.nodes.ollama_generate")
+
+    monkeypatch.setattr(
+        session_module,
+        "_resolve_llama_executable",
+        lambda: (str(llama_bin), "internal"),
+    )
+
+    speculative_payload = [
+        {"kind": "native", "config": {"draft_model": draft_file.name}}
+    ]
+    native_fp_1 = session_module.LlamaCppCreateSessionNode.fingerprint_inputs(
+        model_path=[model_file.name],
+        mmproj_path=[mmproj_file.name],
+        speculative=speculative_payload,
+    )
+    native_fp_2 = session_module.LlamaCppCreateSessionNode.fingerprint_inputs(
+        model_path=[model_file.name],
+        mmproj_path=[mmproj_file.name],
+        speculative=speculative_payload,
+    )
+    assert native_fp_1 == native_fp_2
+
+    runtime_fp_1 = session_module.LlamaCppCreateRuntimeSessionNode.fingerprint_inputs(
+        model_path=[model_file.name],
+        mmproj_path=[mmproj_file.name],
+        speculative=speculative_payload,
+    )
+    runtime_fp_2 = session_module.LlamaCppCreateRuntimeSessionNode.fingerprint_inputs(
+        model_path=[model_file.name],
+        mmproj_path=[mmproj_file.name],
+        speculative=speculative_payload,
+    )
+    assert runtime_fp_1 == runtime_fp_2
+
+    model_file.write_bytes(b"GGUF-model-v2-longer")
+    assert (
+        session_module.LlamaCppCreateSessionNode.fingerprint_inputs(
+            model_path=[model_file.name],
+            mmproj_path=[mmproj_file.name],
+            speculative=speculative_payload,
+        )
+        != native_fp_1
+    )
+    assert (
+        session_module.LlamaCppCreateRuntimeSessionNode.fingerprint_inputs(
+            model_path=[model_file.name],
+            mmproj_path=[mmproj_file.name],
+            speculative=speculative_payload,
+        )
+        != runtime_fp_1
+    )
+
+    from backend.core import BackendError
+
+    monkeypatch.setattr(
+        session_module,
+        "probe_server_model_signature",
+        lambda *, url, model, api_key=None: '{"id":"qwen3","meta":{"n_vocab":151936}}',
+    )
+    connect_fp_1 = session_module.LlamaCppConnectSessionNode.fingerprint_inputs(
+        url=["http://127.0.0.1:9931"],
+        model=["qwen3"],
+        api_key=[""],
+    )
+    connect_fp_2 = session_module.LlamaCppConnectSessionNode.fingerprint_inputs(
+        url=["http://127.0.0.1:9931"],
+        model=["qwen3"],
+        api_key=[""],
+    )
+    assert connect_fp_1 == connect_fp_2
+
+    monkeypatch.setattr(
+        session_module,
+        "probe_server_model_signature",
+        lambda *, url, model, api_key=None: '{"id":"qwen3","meta":{"n_vocab":262144}}',
+    )
+    assert (
+        session_module.LlamaCppConnectSessionNode.fingerprint_inputs(
+            url=["http://127.0.0.1:9931"],
+            model=["qwen3"],
+            api_key=[""],
+        )
+        != connect_fp_1
+    )
+
+    def raise_offline(*, url, model, api_key=None):
+        del url, model, api_key
+        raise BackendError("server offline")
+
+    monkeypatch.setattr(
+        session_module,
+        "probe_server_model_signature",
+        raise_offline,
+    )
+    assert (
+        session_module.LlamaCppConnectSessionNode.fingerprint_inputs(
+            url=["http://127.0.0.1:9931"],
+            model=["qwen3"],
+            api_key=[""],
+        )
+        != session_module.LlamaCppConnectSessionNode.fingerprint_inputs(
+            url=["http://127.0.0.1:9931"],
+            model=["qwen3"],
+            api_key=[""],
+        )
+    )
+
+    for node_cls in (
+        session_module.LlamaCppSessionGenerateNode,
+        session_module.LlamaCppSessionSequentialGenerateNode,
+        session_module.LlamaCppSessionPromptSequentialGenerateNode,
+        decision_module.LlamaCppDecideSessionNode,
+        decision_module.LlamaCppDecideMediaSequentialNode,
+        decision_module.LlamaCppDecidePromptSequentialNode,
+    ):
+        assert node_cls.fingerprint_inputs() == node_cls.fingerprint_inputs()
+        assert node_cls.fingerprint_inputs(
+            seed=(None,)
+        ) == node_cls.fingerprint_inputs(seed=(None,))
+        assert node_cls.fingerprint_inputs(seed=[42]) == node_cls.fingerprint_inputs(
+            seed=[42]
+        )
+        assert node_cls.fingerprint_inputs(seed=[-1]) != node_cls.fingerprint_inputs(
+            seed=[-1]
+        )
+
+    for node_cls in (
+        compact_module.LlamaCppProfiledGenerateNode,
+        compact_module.LlamaCppSequentialGenerateNode,
+        generate_module.LlamaCppImageListGenerateNode,
+    ):
+        assert node_cls.fingerprint_inputs(
+            model_path=[model_file.name],
+            mmproj_path=[mmproj_file.name],
+        ) == node_cls.fingerprint_inputs(
+            model_path=[model_file.name],
+            mmproj_path=[mmproj_file.name],
+        )
+        assert node_cls.fingerprint_inputs(
+            model_path=[model_file.name],
+            mmproj_path=[mmproj_file.name],
+            seed=[0],
+        ) == node_cls.fingerprint_inputs(
+            model_path=[model_file.name],
+            mmproj_path=[mmproj_file.name],
+            seed=[0],
+        )
+        assert node_cls.fingerprint_inputs(
+            model_path=[model_file.name],
+            mmproj_path=[mmproj_file.name],
+            seed=[-1],
+        ) != node_cls.fingerprint_inputs(
+            model_path=[model_file.name],
+            mmproj_path=[mmproj_file.name],
+            seed=[-1],
+        )
+
+    ollama_options_module = importlib.import_module("backend.nodes.ollama_options")
+    ollama_options_cls = ollama_options_module.OllamaImageListOptionsNode
+    assert ollama_options_cls.fingerprint_inputs(
+        use_seed=True, seed=7
+    ) == ollama_options_cls.fingerprint_inputs(use_seed=True, seed=7)
+    assert ollama_options_cls.fingerprint_inputs(
+        use_seed=True, seed=(None,)
+    ) == ollama_options_cls.fingerprint_inputs(use_seed=True, seed=(None,))
+    assert ollama_options_cls.fingerprint_inputs(
+        use_seed=False, seed=7
+    ) != ollama_options_cls.fingerprint_inputs(use_seed=False, seed=7)
+
+    ollama_cls = ollama_module.OllamaImageListGenerateNode
+    assert ollama_cls.fingerprint_inputs() == ollama_cls.fingerprint_inputs()
+    assert ollama_cls.fingerprint_inputs(
+        options=(None,), options_json=[""]
+    ) == ollama_cls.fingerprint_inputs(options=(None,), options_json=[""])
+    assert ollama_cls.fingerprint_inputs(
+        options=[{"seed": 0}]
+    ) == ollama_cls.fingerprint_inputs(options=[{"seed": 0}])
+    assert ollama_cls.fingerprint_inputs(
+        options=None, options_json=['{"seed": 7}']
+    ) == ollama_cls.fingerprint_inputs(options=None, options_json=['{"seed": 7}'])
+    assert ollama_cls.fingerprint_inputs(
+        options=[{}], options_json=[""]
+    ) != ollama_cls.fingerprint_inputs(options=[{}], options_json=[""])
+    assert ollama_cls.fingerprint_inputs(
+        options=[{"seed": -1}]
+    ) != ollama_cls.fingerprint_inputs(options=[{"seed": -1}])
+
+
+def test_cached_sessions_reopen_across_prompt_epochs_only(monkeypatch):
+    install_comfy_api_stub(monkeypatch)
+    for module_name in tuple(sys.modules):
+        if (
+            module_name in {"backend.extension", "backend.routes"}
+            or module_name.startswith("backend.nodes")
+        ):
+            monkeypatch.delitem(sys.modules, module_name)
+
+    from backend.core import BackendError
+    from backend.llama_cpp import llama_cpp_session_cleanup as cleanup_module
+
+    extension_module = importlib.import_module("backend.extension")
+    session_module = importlib.import_module("backend.nodes.llama_cpp_session")
+    server_module = importlib.import_module("backend.backends.llama_cpp_server")
+
+    provider = extension_module.LlamaCppSessionCleanupProvider()
+    provider.on_prompt_start("prompt-1")
+
+    health_calls = 0
+
+    def fake_transport(url, _method, _body, _timeout):
+        nonlocal health_calls
+        if url.endswith("/health"):
+            health_calls += 1
+            return 200, b'{"status":"ok"}'
+        if url.endswith("/models/unload"):
+            return 200, b'{"success":true}'
+        if url.endswith("/v1/chat/completions"):
+            return 200, json.dumps(
+                {"choices": [{"message": {"content": "ok"}}], "timings": {}}
+            ).encode("utf-8")
+        raise AssertionError(f"Unexpected request URL: {url}")
+
+    monkeypatch.setattr(server_module, "_default_transport", fake_transport)
+
+    remote_session = server_module.LlamaCppServerSession(
+        url="http://127.0.0.1:8080",
+        model="model-a",
+        transport=fake_transport,
+    )
+    remote_session.close()
+    with pytest.raises(BackendError, match="already been unloaded"):
+        remote_session.generate(
+            system="",
+            prompt="hi",
+            media=MediaBundle(),
+            max_tokens=8,
+            seed=42,
+            stop="",
+        )
+
+    provider.on_prompt_start("prompt-2")
+    result = remote_session.generate(
+        system="",
+        prompt="hi",
+        media=MediaBundle(),
+        max_tokens=8,
+        seed=42,
+        stop="",
+    )
+    assert result.response == "ok"
+    assert health_calls == 2
+
+    provider.on_prompt_end("prompt-2")
+    assert remote_session.closed is True
+
+    # Even if on_prompt_start is omitted, on_prompt_end advances the epoch.
+    result_after_end = remote_session.generate(
+        system="",
+        prompt="hi again",
+        media=MediaBundle(),
+        max_tokens=8,
+        seed=42,
+        stop="",
+    )
+    assert result_after_end.response == "ok"
+    assert health_calls == 3
+
+    from backend.backends import llama_cpp as native_module
+
+    class FakeNativeLlama:
+        instances = []
+
+        def __init__(self, **_kwargs):
+            self.closed = False
+            FakeNativeLlama.instances.append(self)
+
+        def reset(self):
+            return None
+
+        def close(self):
+            self.closed = True
+
+        def create_chat_completion(self, **_kwargs):
+            return {"choices": [{"message": {"content": "native ok"}}]}
+
+    native_bindings = native_module.LlamaCppBindings(llama_class=FakeNativeLlama)
+    native_session = native_module.LlamaCppSession(
+        model_path="model.gguf",
+        handler="auto",
+        bindings=native_bindings,
+    )
+    provider.on_prompt_start("prompt-native-1")
+    assert (
+        native_session.generate(
+            system="",
+            prompt="hi",
+            media=MediaBundle(),
+            max_tokens=8,
+            seed=42,
+            stop="",
+        ).response
+        == "native ok"
+    )
+    native_session.close()
+    assert FakeNativeLlama.instances[0].closed is True
+    with pytest.raises(BackendError, match="already been unloaded"):
+        native_session.generate(
+            system="",
+            prompt="hi",
+            media=MediaBundle(),
+            max_tokens=8,
+            seed=42,
+            stop="",
+        )
+    provider.on_prompt_end("prompt-native-1")
+    assert (
+        native_session.generate(
+            system="",
+            prompt="hi again",
+            media=MediaBundle(),
+            max_tokens=8,
+            seed=42,
+            stop="",
+        ).response
+        == "native ok"
+    )
+    assert len(FakeNativeLlama.instances) == 2
+
+    monkeypatch.setattr(
+        session_module,
+        "_resolve_llama_executable",
+        lambda: ("llama.exe", "path"),
+    )
+    monkeypatch.setattr(
+        session_module,
+        "_supports_reasoning_preserve",
+        lambda _executable, *, internal: True,
+    )
+    monkeypatch.setattr(
+        session_module,
+        "_resolve_gguf_selection",
+        lambda selection, **_kwargs: "" if selection == "[none]" else str(selection),
+    )
+    monkeypatch.setattr(
+        session_module,
+        "_resolve_file",
+        lambda value, **_kwargs: value or None,
+    )
+
+    starts = []
+
+    class Process:
+        def __init__(self, index):
+            self.url = f"http://127.0.0.1:{45700 + index}"
+            self.closed = False
+
+        def close(self):
+            self.closed = True
+
+    def fake_start(_executable, _arguments, *, internal, api_key=None):
+        del internal, api_key
+        proc = Process(len(starts))
+        starts.append(proc)
+        return proc
+
+    monkeypatch.setattr(session_module, "start_owned_llama_server", fake_start)
+    monkeypatch.setattr(
+        session_module,
+        "list_server_models",
+        lambda *, url, api_key=None: ["owned-model"],
+    )
+
+    provider.on_prompt_start("prompt-3")
+    owned_session = session_module.LlamaCppCreateRuntimeSessionNode.execute(
+        model_path=["model.gguf"],
+        mmproj_path=["[none]"],
+        n_ctx=[4096],
+        verbose=[False],
+    )[0]
+    assert len(starts) == 1
+    provider.on_prompt_end("prompt-3")
+    assert starts[0].closed is True
+
+    # Same epoch after close stays rejected until a new prompt starts.
+    with pytest.raises(BackendError, match="already been unloaded"):
+        owned_session.generate(
+            system="",
+            prompt="hi",
+            media=MediaBundle(),
+            max_tokens=8,
+            seed=42,
+            stop="",
+        )
+
+    provider.on_prompt_start("prompt-4")
+    owned_result = owned_session.generate(
+        system="",
+        prompt="hi",
+        media=MediaBundle(),
+        max_tokens=8,
+        seed=42,
+        stop="",
+    )
+    assert owned_result.response == "ok"
+    assert len(starts) == 2
+    cleanup_module.close_tracked_sessions()
+    assert starts[1].closed is True
