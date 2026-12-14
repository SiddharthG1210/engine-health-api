# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A FastAPI app that serves predictive-maintenance answers for turbofan engines (NASA C-MAPSS dataset) **through chat**, not through raw JSON endpoints. Two PyTorch models trained in [training.ipynb](training.ipynb) sit behind three internal tools, and a two-step Gemini pipeline decides which tools to run for a given question.

The three ML capabilities:

- **`predict_rul`** — 30 cycles × 15 sensors → Remaining Useful Life, in cycles. Core prediction, via a 2-layer LSTM (`EngineRUL`).
- **`anomaly_score`** — 1 cycle × 15 sensors → reconstruction error + `is_anomaly` bool, via an autoencoder (`EngineAutoencoder`) trained only on healthy-engine data (high reconstruction error = doesn't look like healthy behavior).
- **`degradation_stage`** — same input/model as `predict_rul`, plus a rule-based mapping of RUL → stage: Healthy (RUL > 100), Warning (30–100), Critical (< 30).

Two roles reach them differently: **engineers** get all three tools across the whole fleet; **customers** get `degradation_stage` only, on the engines assigned to them, answered in plain language. Gating happens at the tool-list level — a customer's model call never receives the other two function declarations.

Metrics, re-measured against the shipped `ml_artifacts/` (2026-12-07): **RMSE 16.01 cycles** on the official FD001 test set (last 30-cycle window per engine vs `RUL_FD001.txt`, which matches the notebook's saved output). The autoencoder flags **92.0%** of near-failure training cycles (RUL < 20) at a 4.1% rate on healthy ones, and 76% of the 25 test engines with true RUL < 30 at their last cycle. The README's "15.77" and "63.5%" (15.77 is also in `get_rul_window`'s docstring) do **not** reproduce from these artifacts, so don't repeat them. The notebook's "RMSE 3.70" is on a random split of overlapping windows, so it leaks across engines and isn't a real held-out number.

**[plan.md](plan.md) is the build plan and [log.md](log.md) is the per-task changelog. Read `log.md` first** — it records what each task actually did, including deviations from the plan. Code comments cite plan.md's "Amendment A" (multi-engine customers, per-engine attribution) and "Amendment B" (Gemini model choice) by name. When you finish a task, append a short entry to `log.md`, which is the convention the file itself asks for. [buildguide.md](buildguide.md) explains *why* each file exists, in build order. [functionality.md](functionality.md) is the end-user walkthrough of the UI. The original non-agentic build (one `main.py`, three unauthenticated endpoints) is kept on the `v1-non-agentic` branch.

## Layout

```
app/
  main.py         app factory: config check -> create_all -> routers -> static
  config.py       env-backed settings; roles.py: ROLE_TOOL_MAP (the role gate)
  api/            auth_routes, chat_routes, debug_routes
  agents/         Gemini pipeline: routing model -> tool loop -> communicator
  tools/          registry.py's dispatch_tool_call -- the LLM/system choke point
  data_access/    fetchers that build model input from the DB
  ml/             architectures, feature columns, inference (loads artifacts)
  db/             models, session, seed
  static/         frontend (Task 7)
ml_artifacts/     rul_model.pth, autoencoder_model.pth, anomaly_threshold.pkl, scaler.pkl
data/             test_FD001.txt, RUL_FD001.txt (gitignored)
```

## Running it

```bash
pip install -r requirements.txt
python -m app.db.seed          # creates app.db + demo accounts; safe to re-run
uvicorn app.main:app --reload  # single worker only
```

Run from this directory, because `app` is imported as a top-level package. Paths in `app/config.py` (`.env`, `app.db`, `data/`, `ml_artifacts/`) resolve against the repo root no matter where you run from. Needs Python 3.10+: the SQLAlchemy models use `int | None` inside `Mapped[...]`, which is evaluated at import.

Needs a root `.env` with `GEMINI_API_KEY` and `JWT_SECRET_KEY`. `app/main.py` calls `config.validate_runtime_config()` at startup and refuses to boot without them. That check sits in the server factory on purpose, not at import: the seed and `app.ml` import `config` but need neither key, and `app/agents/gemini_client.py` builds its client lazily. So DB setup and inference work before a key exists. Keep it that way. Optional `.env` overrides: `GEMINI_MODEL_ROUTING` and `GEMINI_MODEL_COMMUNICATOR` (both default to `gemini-3.5-flash-lite`, and are kept as two settings on purpose so the two calls can later use different models), `DATABASE_URL`, `DATA_DIR`, `ML_ARTIFACTS_DIR`, `JWT_EXPIRE_MINUTES`. Demo accounts are all password `demo1234`: `engineer@demo.local`, `customer1@demo.local`–`customer4@demo.local`. `customer4` owns two engines, which makes it the account that exercises engine disambiguation. The seed loads all 100 FD001 test engines, picks the 5 demo engines from the true-RUL spread (ids are never hardcoded), and assigns only those 5.

**Schema changes:** there is no Alembic. `create_all` adds missing tables but never missing columns, so changing a model means deleting `app.db` and re-seeding. `has_stale_schema()` in `app/db/seed.py` only detects the missing `engines.label` column. If you add a column, extend that check, or an old DB will pass as "already seeded" and fail later at chat time.

**Checking a prediction without spending Gemini quota:** log in with `POST /api/auth/login` (form-encoded `username`=email, `password`; returns a bearer JWT) as the engineer. Then call `POST /api/debug/predict-rul`, `/anomaly-score` or `/degradation-stage` with `{"engine_id": N}`. These run the same `dispatch_tool_call` as chat, with no LLM, and return exactly the dict the model would have received. Failures come back as HTTP 200 with `ok: false`, not 4xx. `/docs` has an Authorize button that drives the same login.

The four model artifacts must exist in `ml_artifacts/`. They are git-tracked outputs of [training.ipynb](training.ipynb), not generated at startup. If retraining, run the whole notebook top to bottom (needs `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` from the [NASA C-MAPSS dataset](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps); all three are in `../CMaps/` in this workspace) and replace all four. The notebook is a **Google Colab** notebook. It reads from `/content/*.txt`, writes artifacts to its working directory and downloads them via `google.colab.files`, so running it locally means editing those paths.

There is no test suite, linter, or CI config in this repo. The quickest check needs no server, DB or API key: `python -c "import numpy as np; from app.ml import inference; print(inference.predict_rul(np.zeros((30,15))))"` prints `93.68` (the Task 1 value in log.md). A different number means the artifacts, `FEATURE_COLS` or the scaler changed.

## Architecture / data flow you need across files

**`app/ml/` and the training notebook must stay in lockstep — nothing enforces this automatically:**

- **`FEATURE_COLS`** in `app/ml/feature_columns.py` (15 named sensors) must match, in order, the `sensor_cols` the notebook arrives at after dropping constant-value sensors (`sensor_1, 5, 10, 16, 18, 19` are dropped as constant in the FD001 data). If the dataset or drop logic changes, `FEATURE_COLS` must be updated to match, or the scaler/model will silently receive misaligned columns. `app/data_access/fetchers.py` reads DB columns **by name** from this list, never by ORM order.
- **`scaler.pkl`** is a `MinMaxScaler` fit once on training data in the notebook and reused as-is at inference — never refit. Scaling happens in `app/ml/inference.py` and nowhere else; the fetchers return raw values.
- **Model class definitions are duplicated** between `app/ml/architectures.py` and `training.ipynb` (`EngineRUL`, `EngineAutoencoder`). They must be kept structurally identical, since `load_state_dict` will fail or silently mismatch if architecture drifts (input_size=15, hidden_size=64, num_layers=2, dropout=0.2 for the LSTM; 15→8→4→8→15 for the autoencoder).
- **Sequence shape convention**: RUL/degradation expect exactly 30 cycles (`sequence_length=30` in the notebook's `create_sequences`/`get_last_window`) × 15 sensors, unsqueezed to `(1, 30, 15)`. `get_rul_window` pads short engine histories by repeating cycle 1, matching the notebook, and raises if the window it built isn't `(30, 15)`.
- **Anomaly threshold** (`anomaly_threshold.pkl`) is `mean + 2*std` of reconstruction error on healthy-only rows (RUL == 125, i.e. the capped max), computed once in the notebook — not recalculated at request time.
- RUL labels in training are capped at 125 cycles (`df['RUL'].clip(upper=125)`), which is why "healthy" is operationally defined as RUL == 125 for the autoencoder's training set.

**One chat turn, across files:**

`api/chat_routes.py` → `agents/orchestrator.py` (engineer) or `agents/intake.py` (customer) → `agents/tool_loop.py` → `tools/registry.dispatch_tool_call` → `data_access/fetchers.py` → `ml/inference.py`, then `agents/communicator.py` writes the reply.

- **The two roles get two separate routes with two response shapes**: engineers get `{"reply", "tool_calls"}` and customers get `{"reply"}` only. They are separate on purpose, so no `if role == ...` branch can leak the engineer diagnostics panel. Don't merge them.
- **`tool_loop.py` is the single shared loop** for both roles. It runs **every** call in a round, because the model emits parallel calls (e.g. six for "full report on engines 10 and 11"). It echoes each call's `id` in its function response, which is the only thing distinguishing parallel same-tool calls for different engines. It appends the model's own `Content` verbatim, because Gemini 3 thought signatures are rejected if you rebuild it by hand. Budget: `MAX_TOOL_CALLS=10`, `MAX_ROUNDS=5`.
- **Role-specific argument policy goes in the role's module through the `pre_dispatch` hook**, not into `dispatch_tool_call`, which stays role-agnostic. `intake.py` uses that hook to fill `engine_id` for a single-engine customer and to refuse to guess for a multi-engine one.
- **The communicator call has no tools attached**, so it can only phrase results, never fetch them. Customer replies *always* go through it, even small talk, because that's where the plain-language filter lives. The engineer path skips it when no tool ran. Prompts live in `agents/prompts.py`. The Gemini SDK behaviour notes in `gemini_client.py` (automatic function calling disabled, retry/backoff layered over the SDK's own) were verified against `google-genai` 2.19.0, so re-check them if that version changes.
- **Session history stores only the final user message and reply** per turn, never function-call parts, so no stale thought signatures or customer-invisible engine ids get replayed.

**The access model, which several files cooperate to enforce:**

- **The model may *name* an engine; Python decides whether it can be *reached*.** `dispatch_tool_call` in `app/tools/registry.py` is the only place a model-requested action becomes a real one. It takes a keyword-only `allowed_engine_ids` with **no default** — forgetting it is a `TypeError`, not silent full access.
- `allowed_engine_ids=None` means unrestricted and appears in exactly two places: the engineer orchestrator and `app/api/debug_routes.py`. Both are behind `require_role("engineer")`. Widening either gate without changing the scope is a fleet-wide leak. An empty `frozenset()` means "nothing", and it is falsy, so the scope check must stay `if scope is not None and ...`. Shortening it to `if scope and ...` would let a customer with no engines through.
- **Tool access is checked twice on purpose.** `get_tools_for_role` in `app/tools/access.py` decides what a role is *offered*, and `dispatch_tool_call` re-reads `ROLE_TOOL_MAP` to decide what may *run*. Then `assert_engine_access` (in `app/auth/dependencies.py`) checks ownership on the loaded row. Don't remove any of these as redundant.
- A refused engine is **never** substituted for one the caller does own, and "doesn't exist" and "isn't yours" return the identical sentence — three different messages would let someone enumerate the fleet.
- Errors from dispatch are **returned, not raised**, so one bad engine number in a six-call question doesn't take the five good answers down with it.
- **Changing `ROLE_TOOL_MAP` has two side effects.** `app/agents/intake.py` raises `RuntimeError` at import if customers get anything other than exactly `["degradation_stage"]`, because its single-engine fill-in and the intake prompt assume one tool. Separately, `assert_engine_access` denies every role it doesn't name, so a new role such as `technician` also needs a branch there.
- `Engine.label` ("Engine A") is interpolated verbatim into the customer system prompt. It must stay seed-written only, because a user-editable label would be a prompt-injection channel. `Engine.true_rul_at_cutoff` is ground truth for seeding and verification, and inference and agent code must never read it.

## Known gaps to be aware of when editing

- **Chat history is in memory** (`app/agents/session_store.py`) and resets on restart. That is deliberate at this stage — and it is why the server must run with a **single worker**. `session_store.clear_history()` exists, but no route calls it, so the only way to clear a conversation is to restart the server.
- **Free-tier Gemini limits are real**: roughly 5–7 chat messages per minute (`gemini-3.5-flash-lite`, 15 requests/min, and one turn costs at least two calls). Hitting it shows "The assistant is busy" — that's the limit working, not a broken route. See log.md, Task 5, for measured numbers; the published docs were wrong.
- `scikit-learn` is pinned to `==1.6.1` in `requirements.txt`, the version `scaler.pkl` was pickled with. Don't unpin it: the scaler is loaded as-is and never refit, so a `MinMaxScaler` internals change would shift every prediction with only an `InconsistentVersionWarning` to show for it. Re-fitting under a newer version needs `train_FD001.txt`, which isn't in the repo (it is in `../CMaps/`). An environment installed before this pin may still be on a newer version — check with `python -c "import sklearn; print(sklearn.__version__)"` if you see that warning at startup.
- `User.created_at` is naive UTC by design — SQLite cannot hold a timezone on a `DateTime` column, so the default factory strips it rather than let an aware value round-trip into a naive one. Compare against `datetime.now(timezone.utc).replace(tzinfo=None)`, never a bare `datetime.now()`. (Was a `TypeError` waiting to happen; fixed.)
- A blank `JWT_EXPIRE_MINUTES=` in `.env` makes `int("")` raise at import, bypassing the documented default of 60.
