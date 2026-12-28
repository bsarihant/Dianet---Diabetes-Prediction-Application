# DiaNet Workspace Rules for IBM Bob

## Project Overview
- **App**: DiaNet — Neural Network Diabetes Risk Predictor + OpenAI ChatGPT API Chatbot.
- **Stack**: FastAPI (Python 3.12), NumPy / PyTorch MLP, Tailwind CSS (CDN), Chart.js (CDN), vanilla JS, `httpx`, `python-dotenv`.
- **Deployment**: Vercel serverless via `api/index.py` + `vercel.json` (`bsa3/dianet-diabetes-prediction`, URL: `https://dianet-diabetes-prediction.vercel.app`).
- **Key Theme**: Dark slate (`slate-900` / `slate-800/60`) glassmorphism with `brand` teal (`#14b8a6`) and emerald accents.

## Security Rules (Always Follow)
- **Never** read, print, log, or commit `OPENAI_API_KEY` or `.env` files.
- Keep `OPENAI_API_KEY` strictly server-side (local `.env` or Vercel Environment Variables), or optional in-memory `X-OpenAI-API-Key` header for session-only testing (never stored on disk, cookies, `localStorage`, or logs).
- Redact active API keys from all upstream OpenAI error messages (`_extract_error_message` in `app/chatbot.py`).
- Always escape HTML before rendering Markdown in `app/static/js/app.js` (`renderSafeMarkdown`).

## Truthfulness Rules for Chatbot Modes
- When `OPENAI_API_KEY` is absent and `allow_fallback: true` is passed by the UI, `app/chatbot.py` uses `DiaNet Built-in Clinical Guide` (`source: "local_fallback"`, `usage` fields `null`). Never disguise fallback output as live OpenAI/ChatGPT responses or invent token counts.
- Direct calls to `POST /api/chat` with `allow_fallback: false` (default) must return HTTP `503` (`API_KEY_NOT_CONFIGURED`) when no key is configured.

## Runtime Constraints
- Keep `requirements.txt` lightweight for Vercel serverless (do **not** add `torch`, `pandas`, or `scikit-learn` to `requirements.txt`).
- `serve_home` in `app/main.py` returns `HTMLResponse` directly (not `Jinja2Templates.TemplateResponse`) to avoid Starlette/Jinja2 dict-caching crashes on Vercel.
- Verify changes with:
  1. `python test_app.py`
  2. `node --check app/static/js/app.js`
