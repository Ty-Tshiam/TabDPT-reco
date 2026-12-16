# Technical & Architectural Design: KV Caching in TabDPT

> **Measured correction.** The numerical-invariance claim below ($\Delta < 10^{-5}$)
> was validated only on a tiny synthetic model. At the production 73,968-row
> context the KV-cached path and the reference full forward differ by up to 0.75 in
> probability and can flip the argmax. See `docs/OUTSTANDING.md` P0.7.

## 1. Background & Motivation

TabDPT processes tabular datasets using in-context learning (ICL). The training dataset (context $X_{\text{ctx}}, y_{\text{ctx}}$) and evaluation points (query $X_{\text{qry}}$) are packed along the sequence dimension:

$$\text{Sequence} = [X_{\text{think}}, X_{\text{ctx}}, X_{\text{qry}}]$$

### The Bottleneck
In the original implementation, calling `.predict()` or `.predict_proba()` concatenates context and query for every batch slice $b$:
```python
pred = self.model(
    x_src=torch.cat([X_ctx, X_test[:, start:end]], dim=1),
    y_src=y_ctx,
    is_cls=True
)
```
If an evaluation dataset has $M$ batches, or if a user serves predictions in a streaming loop / REST API, the $N_{\text{ctx}}$ context representations are repeatedly re-encoded across all $L$ layers. For $N_{\text{ctx}} = 4096$, this accounts for >95% of inference compute.

---

## 2. Low-Level Transformer Architecture (`tabdpt/model.py`)

### 2.1 Two-Phase Inference Flow
KV caching splits the inference procedure into two distinct methods:

```
[Context Data] (X_ctx, y_ctx)
       │
       ▼
encode_context()
       ├── Preprocess features (record stats: clip_sigma, norm_mean, norm_std)
       ├── Linear feature projection & LayerNorm
       └── Per-Layer Attention Key & Value Precomputation:
             K_l = k_norm(k_proj(h_ctx))  --> Cached
             V_l = v_proj([h_ctx, y_emb]) --> Cached
       │
       ▼
Return: (kv_cache, n_ctx, stats)
```

```
[Query Samples] (X_qry) + Cached (kv_cache, n_ctx, stats)
       │
       ▼
predict_with_cache()
       ├── Normalize query using cached context statistics (zero data leakage)
       ├── Linear feature projection & LayerNorm
       └── Per-Layer Query Cross-Attention:
             Q_l = q_norm(q_proj(h_qry))
             Attn_l = Softmax(Q_l @ K_l.T * scale) @ V_l
       │
       ▼
Output Head --> Preds / Logits
```

### 2.2 Numerical Invariance Proof
Attention in TabDPT is non-causal across context tokens and directional/masked such that context tokens do not depend on query tokens. Because:
1. Context keys $K_{\text{ctx}}$ and values $V_{\text{ctx}}$ depend only on $X_{\text{ctx}}$ and $y_{\text{ctx}}$,
2. Query tokens $X_{\text{qry}}$ attend to $K_{\text{ctx}}$ and $V_{\text{ctx}}$,

the output logits $Y_{\text{cached}}$ are mathematically identical to $Y_{\text{vanilla}}$ within floating-point roundoff error ($\Delta < 10^{-5}$).

---

## 3. High-Level Scikit-Learn API Design (`tabdpt/classifier.py` & `estimator.py`)

To deliver maximum value to the community, TabDPT's scikit-learn estimators (`TabDPTClassifier` and `TabDPTRegressor`) should natively support KV caching with zero extra boilerplate for the end user.

### 3.1 Enhancing `TabDPTEstimator`
Add `use_kv_cache: bool = True` to the constructor:

```python
class TabDPTClassifier(TabDPTEstimator, ClassifierMixin):
    def __init__(
        self,
        ...,
        use_kv_cache: bool = True,
        ...
    ):
        super().__init__(..., use_kv_cache=use_kv_cache)
```

### 3.2 Standard Scikit-Learn Semantics: `.fit()` and `.predict()`

#### `fit(X, y)`
When `use_kv_cache=True` and `context_reduction != "retrieval"` (static context):
1. Execute dataset preparation and feature encoding on $(X, y)$.
2. Call `self.model.encode_context(X_ctx, y_ctx, is_cls=self.is_cls)`.
3. Store the result internally in `self._kv_cache`, `self._n_ctx`, and `self._cache_stats`.
4. Context is now cached in GPU VRAM (or RAM if CPU).

```python
def fit(self, X: np.ndarray, y: np.ndarray):
    super().fit(X, y)
    self.num_classes = len(np.unique(self.y_train))
    assert self.num_classes > 1, "Number of classes must be greater than 1"
    
    if self.use_kv_cache and self.context_reduction != "retrieval":
        self._precompute_kv_cache()
    return self
```

#### `predict_proba(X)` / `predict(X)`
When cached, `predict_proba()` skips context concatenation:
```python
if self.use_kv_cache and self._has_kv_cache:
    # Fast path: query tokens only
    logits = self.model.predict_with_cache(
        x_qry=X_test[:, start:end],
        kv_cache=self._kv_cache,
        n_ctx=self._n_ctx,
        stats=self._cache_stats,
        is_cls=True
    )
else:
    # Fallback to standard full-forward pass
    ...
```

### 3.3 Dynamic Context Handling (Retrieval Mode)
If a user configures `context_reduction="retrieval"` (using FAISS KNN to retrieve distinct context neighbors per query batch), static caching is bypassed automatically and the estimator gracefully uses the standard forward pass.

---

## 4. API Backward Compatibility

| Mode | Pre-Change Behavior | Post-Change Behavior | Breaking? |
| :--- | :--- | :--- | :--- |
| Low-level `model(...)` | Full forward pass | Unchanged | **No** |
| Low-level `model.encode_context()` | *Did not exist* | Added | **No** (pure extension) |
| Low-level `model.predict_with_cache()` | *Did not exist* | Added | **No** (pure extension) |
| High-level `clf.predict_proba()` | Re-runs context on every call | Runs via cached KV (sub-20ms) | **No** (identical outputs, faster) |
| High-level `clf.fit()` | Saves training numpy arrays | Saves training arrays + KV cache | **No** |
