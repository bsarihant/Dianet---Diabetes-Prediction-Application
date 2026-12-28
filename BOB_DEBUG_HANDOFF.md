# DiaNet — IBM Bob Debugging Handoff & Checklist

Open `e:\NEURAL NETWORKS` in **IBM Bob** (workspace rules are pre-loaded from `.bob/rules/01-dianet-context.md` and secrets are excluded via `.bobignore`), then paste the prompt below into Bob chat.

---

## Copy-Paste Prompt for IBM Bob

> Debug the DiaNet web application in `e:\NEURAL NETWORKS` (live URL: `https://dianet-diabetes-prediction.vercel.app`). Read `.bob/rules/01-dianet-context.md` first. Run `python test_app.py` and `node --check app/static/js/app.js`, check the key risk areas below, and report concrete bugs with minimal, verified fixes. Do not read or print `.env` or any API keys, and keep `requirements.txt` lightweight for Vercel (no `torch`/`pandas`/`scikit-learn`).

---

## Architecture Map

| Path | Responsibility |
| :--- | :--- |
| `api/index.py`, `vercel.json` | Vercel Python 3.12 serverless entrypoint & catch-all routing |
| `app/main.py` | FastAPI endpoints: `/`, `/api/predict`, `/api/model-info`, `/api/sample-data`, `/api/chat/status`, `/api/chat` |
| `app/chatbot.py` | OpenAI ChatGPT API client (`httpx`), grounded system prompt, secret redaction, and `DiaNet Built-in Clinical Guide` fallback |
| `app/schemas.py` | Pydantic v2 request/response schemas (including `ChatRequest`, `ChatResponse`, `ChatStatusResponse`) |
| `app/templates/index.html` | Single-page dashboard: `Predictor`, `AI Chatbot`, `Neural Architecture` tabs + floating quick-chat drawer |
| `app/static/js/app.js` | Sliders, Chart.js radar chart, chatbot UI, `sessionApiKey` (memory only), safe Markdown renderer |
| `app/static/css/style.css` | Dark-slate/teal glassmorphism, glow effects, typing dots, `.chat-prose` styles |
| `model/neural_network.py`, `model/train.py` | Dual-engine MLP (`PyTorch Deep MLP` locally + pure `NumPy MLP` on Vercel) |
| `model/model_weights.{pt,json}`, `model_metrics.json`, `scaler_params.json` | Saved weights, test metrics, and Z-score scaler params |
| `test_app.py` | 11 automated checks covering predictor, model info, chat status, fallback, session header key, reasoning model, and error redaction |

---

## Current Known State (Verified 2026-12-28)

- `python test_app.py`: **11/11 passing** locally.
- `node --check app/static/js/app.js`: **valid syntax**.
- Live Vercel checks (`https://dianet-diabetes-prediction.vercel.app`):
  - `GET /` → `200` (contains `sessionApiKeyInput`)
  - `GET /static/js/app.js` → `200` (contains `applySessionApiKey`)
  - `GET /api/chat/status` → `200` (`configured: false`)
  - `POST /api/chat` (`allow_fallback: true`) → `200` (`source: "local_fallback"`, zero fake tokens)
  - `POST /api/chat` (strict, default `allow_fallback: false`) → `503` (`API_KEY_NOT_CONFIGURED`)
- Vercel env vars (`npx vercel env ls`): **none set** (`OPENAI_API_KEY` not yet configured locally or on Vercel).

---

## Priority Debug Checklist for IBM Bob

1. **Local vs. Vercel ML Engine Parity (`app/main.py`, `model/train.py`, `model/model_metrics.json`)**
   - Locally, `torch` is installed, so `/api/predict` runs `PyTorch Deep MLP` (`model/model_weights.pt`).
   - On Vercel (`requirements.txt` excludes `torch`), `/api/predict` runs `NumPy MLP` (`model/model_weights.json`), while `GET /api/model-info` still reports `PyTorch Deep MLP` metrics from `model_metrics.json`.
   - Also check `model/train.py#L203-L204`: `feature_importance` is derived from `np_mlp.weights[0]` even when `active_engine` is `"PyTorch Deep MLP"` (`model/train.py#L197`).

2. **Raw LaTeX Rendered as Plain Text (`app/templates/index.html#L757`)**
   - Line 757 renders `Sigmoid Activation: \(P(\text{Diabetes} = 1)\)` without KaTeX/MathJax loaded. Replace with clean HTML/text (e.g., `P(Diabetes = 1)`).

3. **Live OpenAI ChatGPT API End-to-End Test (once key is configured)**
   - Add `OPENAI_API_KEY` via Vercel (`npx vercel env add OPENAI_API_KEY production`) or session-only `Quick Connect` input in the UI.
   - Confirm `POST /api/chat` returns `source: "openai"`, real `usage` counts, `latency_ms`, and handles `401` / `429` / timeout cleanly without leaking the key.
   - Verify non-reasoning (`gpt-4o-mini`) vs reasoning (`o3-mini` / `gpt-5*`) payload differences (`temperature` omitted for reasoning models).

4. **Frontend UX & Edge Cases (`app/static/js/app.js`, `app/templates/index.html`)**
   - Check `renderSafeMarkdown()` for edge cases (nested lists, multiline bold, code blocks containing markdown characters).
   - Check `applySessionApiKey()` / `clearSessionApiKey()` / `openApiSetupPanel()` behavior on both desktop and mobile viewports.
   - Check `syncChatConnectionUI()` when `DOMContentLoaded` calls `initChatbotUI()` and `loadPreset('borderline')` concurrently (verify context snapshot and welcome banner update smoothly).
   - Check `askAIAboutCurrentResult()` when clicked before the first prediction completes.
   - Inspect floating drawer (`#chatDrawer`) positioning and header tab wrapping on narrow screens (`375px` width).

5. **Vercel Deployment & Runtime Logs**
   - Inspect logs: `npx vercel logs dianet-diabetes-prediction.vercel.app`
   - Note Vercel CLI output lists `deploymentProtection: ["vercel_authentication"]` — verify public access in an incognito browser if sharing externally.

---

## Safe Verification & Debug Commands

```powershell
# Run automated backend & mocked OpenAI tests
python test_app.py

# Check JavaScript syntax
node --check app/static/js/app.js

# Run local dev server
python run.py

# Check Vercel env var names (never prints values) & runtime logs
npx vercel env ls
npx vercel logs dianet-diabetes-prediction.vercel.app

# Set OPENAI_API_KEY on Vercel & redeploy (input hidden)
npx vercel env add OPENAI_API_KEY production
npx vercel --prod --yes
```
