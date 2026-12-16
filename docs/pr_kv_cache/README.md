# TabDPT Upstream Pull Request Workspace

> **Measured correction.** The equivalence claim in these documents
> ($\Delta < 10^{-5}$) was validated only on a tiny synthetic model. At the
> production 73,968-row context the KV-cached path and the reference full forward
> differ by up to 0.75 in probability and can flip the argmax. See
> `docs/OUTSTANDING.md` P0.7.

Welcome to the PR staging workspace for contributing **KV Caching Inference Acceleration** to the official **Layer 6 AI TabDPT** repository ([`layer6ai-labs/TabDPT-inference`](https://github.com/layer6ai-labs/TabDPT-inference)).

---

## 🎯 Contribution Objective

TabDPT is an in-context tabular foundation model. In vanilla TabDPT, whenever query points are predicted, the entire sequence (context training set + query samples) is concatenated and processed through all transformer layers from scratch.

This contribution introduces **two-phase KV Caching**:
1. **Context Encoding (`encode_context`)**: Computes Key-Value projections across all transformer encoder layers and captures data preprocessing statistics once.
2. **Cached Query Inference (`predict_with_cache`)**: Queries attend to cached context keys/values, eliminating redundant $O(N_{\text{ctx}}^2)$ recalculation.
3. **Scikit-Learn High-Level Integration**: Allows `TabDPTClassifier` and `TabDPTRegressor` to precompute context KV cache during `.fit()` (or lazily), enabling true sub-20ms `.predict()` and `.predict_proba()` inference.

---

## 📁 Workspace Structure

| File | Purpose |
| :--- | :--- |
| [`ARCHITECTURE_DESIGN.md`](./ARCHITECTURE_DESIGN.md) | Technical architecture, tensor shapes, and scikit-learn API design (`TabDPTModel` + `TabDPTClassifier`/`Regressor`). |
| [`CONTRIBUTING_GUIDE.md`](./CONTRIBUTING_GUIDE.md) | Step-by-step Git & GitHub workflow, upstream branching, linting commands, and PR checklist. |
| [`PR_DRAFT.md`](./PR_DRAFT.md) | Ready-to-use GitHub Pull Request title, description, benchmark table, and testing notes. |
| [`BENCHMARKS.md`](./BENCHMARKS.md) | Empirical latency and memory benchmark methodology and comparison tables. |

---

## 🚀 Execution Checklist

- [x] Core low-level KV cache implemented in `TabDPTModel` & `TransformerEncoderLayer`.
- [x] Mathematical equivalence validated ($\max |\Delta| < 10^{-5}$) in `tests/test_kv_cache.py`.
- [x] Design and implement high-level scikit-learn integration (`TabDPTClassifier.fit` + `predict_proba` + `TabDPTRegressor`).
- [x] Estimator equivalence & batch invariance tests implemented (all 9 tests passing).
- [ ] Push changes to personal fork (`Ty-Tshiam/TabDPT-inference`).
- [ ] Open Pull Request to upstream (`layer6ai-labs/TabDPT-inference`).
