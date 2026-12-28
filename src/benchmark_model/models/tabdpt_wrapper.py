"""
TabDPT Benchmark Wrapper: Vanilla Full-Forward vs. KV-Cached Inference.

Both variants run the *real* model. There is no synthetic fallback: if neither a
live Triton endpoint nor the local model artifacts are available, the wrapper
raises :class:`TabDPTUnavailableError` so a benchmark can never report fabricated
metrics.

Backends, in priority order:
1. Live Triton gRPC server (``TRITON_GRPC_URL``) serving the KV-cached model.
2. In-process TabDPT loaded from ``model_repo/tabdpt/3/model.pt``.
3. An injected ``predictor`` callable (tests / custom runtimes only).
"""

from __future__ import annotations

import socket
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from src.benchmark_model.base import BaseRecommender
from src.config import (
    CONTEXT_TENSOR_PATH,
    KV_CACHE,
    MODEL_ARTIFACT,
    MODEL_CONFIG,
    TRITON_GRPC_URL,
    Y_TENSOR_PATH,
)

# Allow the in-process backend to import the vendored TabDPT package even when
# it has not been pip-installed (requirements.txt does `-e src/TabDPT-inference`).
_TABDPT_SRC = Path(__file__).resolve().parents[2] / "TabDPT-inference" / "src"
if _TABDPT_SRC.exists() and str(_TABDPT_SRC) not in sys.path:
    sys.path.insert(0, str(_TABDPT_SRC))

NUM_CLASSES = 16
FEATURE_WIDTH = 128


class TabDPTUnavailableError(RuntimeError):
    """Raised when no real TabDPT backend (Triton or local artifacts) is available."""


def _triton_reachable(url: str, timeout: float = 0.25) -> bool:
    """Cheap TCP probe so we never construct a client for a dead endpoint."""
    host, separator, port = url.rpartition(":")
    if not separator:
        host, port = url, "8001"
    try:
        with socket.create_connection(
            (host or "localhost", int(port)), timeout=timeout
        ):
            return True
    except (OSError, ValueError):
        return False


class TabDPTRecommender(BaseRecommender):
    """TabDPT In-Context Transformer Recommender (KV-Cached or Vanilla Full-Forward)."""

    def __init__(
        self,
        use_kv_cache: bool = True,
        triton_url: str = TRITON_GRPC_URL,
        device: str | None = None,
        use_gpu_profile: bool = True,
        predictor: Callable[[np.ndarray], np.ndarray] | None = None,
        allow_context_leakage: bool = False,
    ):
        name = "TabDPT (KV-Cached)" if use_kv_cache else "TabDPT (Vanilla Full-Forward)"
        family = (
            "Foundation Model (KV-Cache)"
            if use_kv_cache
            else "Foundation Model (Full Forward)"
        )
        super().__init__(name=name, family=family)
        self.use_kv_cache = use_kv_cache
        self.triton_url = triton_url
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_gpu_profile = use_gpu_profile
        self.allow_context_leakage = allow_context_leakage

        self.client = None
        self.is_triton_live = False
        self.backend: str | None = None
        self.unavailable_reason: str | None = None

        self._injected_predictor = predictor
        self._model = None
        self._kv_cache = None
        self._n_ctx = None
        self._stats = None
        self._x_ctx = None
        self._y_ctx = None

        self._init_connection()

    # ------------------------------------------------------------------ setup
    def _init_connection(self) -> None:
        if self._injected_predictor is not None:
            self.backend = "injected"
            return

        # The Triton model repository serves the KV-cached variant only. The
        # vanilla full-forward variant must run in-process, otherwise it would
        # silently measure the cached server and the comparison would be fake.
        if self.use_kv_cache and self._try_triton():
            return

        if self._try_local():
            return

        self.backend = None
        self.unavailable_reason = (
            "No TabDPT backend available: Triton is not reachable at "
            f"{self.triton_url}, and local artifacts are missing "
            f"(model={MODEL_ARTIFACT}, kv_cache={KV_CACHE}). "
            "Start the Triton server, run scripts/save_model.py to materialize the "
            "model artifacts, or deselect the TabDPT models."
        )

    def _try_triton(self) -> bool:
        if not _triton_reachable(self.triton_url):
            return False

        client = None
        try:
            import tritonclient.grpc as grpcclient

            client = grpcclient.InferenceServerClient(url=self.triton_url)
            if client.is_server_ready() and client.is_model_ready("tabdpt"):
                self.client = client
                self.is_triton_live = True
                self.backend = "triton"
                return True
        except Exception:  # noqa: BLE001, S110 - connection failure means "not available"
            pass

        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001, S110 - best-effort cleanup
                pass

        self.client = None
        self.is_triton_live = False
        return False

    def _try_local(self) -> bool:
        """Load the real model in-process when the local artifacts exist."""
        if not MODEL_ARTIFACT.exists():
            return False
        if self.use_kv_cache and not KV_CACHE.exists():
            return False
        if not self.use_kv_cache and not (
            CONTEXT_TENSOR_PATH.exists() and Y_TENSOR_PATH.exists()
        ):
            return False

        try:
            from tabdpt.model import TabDPTModel

            settings = dict(MODEL_CONFIG["settings"])
            if self.device == "cpu":
                settings["use_flash"] = False

            model = TabDPTModel(**settings)
            state_dict = torch.load(str(MODEL_ARTIFACT), map_location=self.device)
            model.load_state_dict(state_dict)

            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            model.to(self.device, dtype=dtype).eval()
            self._model = model

            if self.use_kv_cache:
                self._kv_cache, self._n_ctx, self._stats = torch.load(
                    str(KV_CACHE), map_location=self.device
                )
            else:
                x_ctx = torch.load(CONTEXT_TENSOR_PATH, map_location=self.device)
                y_ctx = torch.load(Y_TENSOR_PATH, map_location=self.device)
                # Keep context in float32 so TabDPTModel.forward computes fp32
                # preprocessing stats without extra bf16 rounding.
                self._x_ctx = x_ctx.to(dtype=torch.float32).unsqueeze(0)
                self._y_ctx = y_ctx.to(dtype=torch.long).unsqueeze(0)
                self._n_ctx = int(self._y_ctx.shape[1])

            self.backend = "local"
            return True
        except Exception:  # noqa: BLE001 - fall through to the unavailable error
            self._model = None
            return False

    def _ensure_backend(self) -> None:
        if self.backend is None:
            raise TabDPTUnavailableError(
                self.unavailable_reason or "TabDPT unavailable"
            )

    # --------------------------------------------------------------- interface
    def fit(self, X: np.ndarray, y: np.ndarray) -> TabDPTRecommender:
        """TabDPT is pre-trained; ``fit`` validates backend & prevents leakage.

        When evaluating on a subset split of ``context.pt`` (rather than a
        disjoint hold-out cohort like May 2016):
        - Vanilla TabDPT replaces its in-memory context strictly with ``(X, y)``
          so held-out test rows are never in the context.
        - KV-Cached TabDPT refuses to evaluate a precomputed full-context cache
          against a subset split unless ``allow_context_leakage=True``.
        """
        self._ensure_backend()
        n_train = len(X)
        if self.backend == "local":
            if self.use_kv_cache:
                if (
                    not self.allow_context_leakage
                    and self._n_ctx is not None
                    and n_train != self._n_ctx
                ):
                    raise ValueError(
                        f"Context leakage blocked: precomputed KV cache encodes "
                        f"{self._n_ctx} rows, but fit() received {n_train} rows "
                        "(e.g. a split of context.pt). Use --eval-source may2016 "
                        "so X_train is the full disjoint context, or rebuild the "
                        "cache strictly on X_train."
                    )
            else:
                if self._x_ctx is None or n_train != self._x_ctx.shape[1]:
                    X_pad = self._pad(np.asarray(X, dtype=np.float32))
                    self._x_ctx = torch.as_tensor(
                        X_pad, device=self.device, dtype=torch.float32
                    ).unsqueeze(0)
                    self._y_ctx = torch.as_tensor(
                        np.asarray(y, dtype=np.int64),
                        device=self.device,
                        dtype=torch.long,
                    ).unsqueeze(0)
                    self._n_ctx = n_train
        self.training_time_sec = 0.0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._ensure_backend()
        X = np.asarray(X, dtype=np.float32)

        if self.backend == "injected":
            return self._predict_injected(X)
        if self.backend == "triton":
            return self._predict_triton(X)
        return self._predict_local(X)

    # -------------------------------------------------------------- prediction
    def _predict_injected(self, X: np.ndarray) -> np.ndarray:
        probs = np.asarray(self._injected_predictor(X), dtype=np.float32)
        if probs.shape != (len(X), NUM_CLASSES):
            raise ValueError(
                f"Injected predictor returned {probs.shape}; expected "
                f"({len(X)}, {NUM_CLASSES})."
            )
        return probs

    def _pad(self, X: np.ndarray) -> np.ndarray:
        if X.shape[1] < FEATURE_WIDTH:
            padding = np.zeros(
                (X.shape[0], FEATURE_WIDTH - X.shape[1]), dtype=np.float32
            )
            return np.hstack([X, padding])
        return X[:, :FEATURE_WIDTH]

    def _predict_triton(self, X: np.ndarray) -> np.ndarray:
        import tritonclient.grpc as grpcclient

        X_padded = self._pad(X)
        all_probs = []
        for i in range(len(X_padded)):
            sample_qry = X_padded[i : i + 1].reshape(1, 1, FEATURE_WIDTH)
            inputs = [
                grpcclient.InferInput("QUERY_FEATURES", [1, 1, FEATURE_WIDTH], "FP32")
            ]
            inputs[0].set_data_from_numpy(sample_qry)
            outputs = [grpcclient.InferRequestedOutput("PROBABILITIES")]
            res = self.client.infer(model_name="tabdpt", inputs=inputs, outputs=outputs)
            all_probs.append(res.as_numpy("PROBABILITIES").squeeze())
        return np.vstack(all_probs)

    def _predict_local(self, X: np.ndarray) -> np.ndarray:
        X_padded = self._pad(X)
        # Keep query in float32 so TabDPTModel applies fp32 preprocessing stats
        # before casting to model dtype.
        x_qry = torch.as_tensor(
            X_padded, device=self.device, dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():
            if self.use_kv_cache:
                logits = self._model.predict_with_cache(
                    x_qry, self._kv_cache, self._n_ctx, self._stats
                )
            else:
                x_full = torch.cat([self._x_ctx.to(torch.float32), x_qry], dim=1)
                logits = self._model(x_full, self._y_ctx, is_cls=True)

        if logits.ndim == 3:
            # TabDPT returns (M, 1, F) for queries and (1, M, F) for batches;
            # collapse whichever dimension is the singleton.
            if logits.shape[0] == 1:
                logits = logits.squeeze(0)
            elif logits.shape[1] == 1:
                logits = logits.squeeze(1)
        probs = torch.softmax(logits[..., :NUM_CLASSES].float(), dim=-1)
        return probs.reshape(-1, NUM_CLASSES).cpu().numpy()


class TabDPTVanillaRecommender(TabDPTRecommender):
    """Vanilla TabDPT Recommender executing full-sequence forward pass without KV caching."""

    def __init__(self, **kwargs):
        super().__init__(use_kv_cache=False, **kwargs)


class TabDPTKVCacheRecommender(TabDPTRecommender):
    """TabDPT Recommender accelerated via precomputed attention KV caching."""

    def __init__(self, **kwargs):
        super().__init__(use_kv_cache=True, **kwargs)
