# Git & Contribution Roadmap: Upstream TabDPT PR

This guide provides the exact command-line steps to fork, prepare, test, and submit your pull request to [`layer6ai-labs/TabDPT-inference`](https://github.com/layer6ai-labs/TabDPT-inference).

---

## 🛠️ Step 1: Fork and Clone

1. Navigate to [https://github.com/layer6ai-labs/TabDPT-inference](https://github.com/layer6ai-labs/TabDPT-inference) on your browser.
2. Click **Fork** (top-right) into your personal GitHub account (`Ty-Tshiam`).
3. Clone your personal fork locally to a clean staging directory:
   ```bash
   git clone https://github.com/Ty-Tshiam/TabDPT-inference.git tabdpt-upstream-fork
   cd tabdpt-upstream-fork
   ```
4. Add the original repository as `upstream`:
   ```bash
   git remote add upstream https://github.com/layer6ai-labs/TabDPT-inference.git
   git fetch upstream
   ```

---

## 🌿 Step 2: Create a Feature Branch

Always create a descriptive branch name tracking upstream `main`:
```bash
git checkout -b feat/kv-cache-inference upstream/main
```

---

## 💻 Step 3: Apply the Code Changes

The PR should modify only the necessary files:
1. `src/tabdpt/model.py`:
   - Add `encode_context()` and `predict_with_cache()` to `TabDPTModel`.
   - Add `encode_context()` and `forward_query()` to `TransformerEncoderLayer`.
2. `src/tabdpt/classifier.py` & `src/tabdpt/regressor.py` (and `estimator.py`):
   - Add `use_kv_cache: bool = True` argument.
   - Precompute cache in `fit()` and leverage cache in `predict_proba()` / `predict()`.
3. `tests/test_kv_cache.py`:
   - Unit tests verifying exact numerical equivalence, 2D/3D shapes, and regression/classification modes.

---

## 🧪 Step 4: Run Tests & Linters

Ensure all tests pass and formatting complies with upstream standards:
```bash
# Run the test suite
pytest tests/test_kv_cache.py -v

# Check linting and style
ruff check .
ruff format --check .
```

---

## 📦 Step 5: Commit and Push

Use clean, semantic git commits:
```bash
git add src/tabdpt/model.py src/tabdpt/estimator.py src/tabdpt/classifier.py src/tabdpt/regressor.py
git commit -m "feat: implement two-phase KV caching for low-latency inference"

git add tests/test_kv_cache.py
git commit -m "test: add mathematical equivalence tests for KV cache"

git push -u origin feat/kv-cache-inference
```

---

## 🚀 Step 6: Submit the Pull Request

1. Go to your fork on GitHub (`https://github.com/Ty-Tshiam/TabDPT-inference`).
2. Click **Compare & pull request**.
3. Set base repository to `layer6ai-labs/TabDPT-inference` and base branch to `main`.
4. Copy the pre-written title and markdown body from [`PR_DRAFT.md`](./PR_DRAFT.md).
5. Click **Create Pull Request**!
