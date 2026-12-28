# DiaNet — Bio-Aurora v2.0

A full-stack web application for predicting type-2 diabetes risk using a dual-engine Multi-Layer Perceptron neural network (`PyTorch Deep MLP` locally, pure `NumPy MLP` on Vercel serverless), paired with a Login & Personal Health Dashboard and an integrated **OpenAI ChatGPT API AI Assistant**.

**Live Demo:** [https://dianet-diabetes-prediction.vercel.app](https://dianet-diabetes-prediction.vercel.app)

---

## Features

- **Obsidian Bio-Aurora UI & Animations**
  - Deep obsidian-indigo glassmorphism with drifting violet, neon orchid, and glacial cyan aurora orbs.
  - Branded rotating bio-neural page preloader (`#pageLoader`), staggered card entrance animations, animated ECG pulse graphic, shimmer CTAs, and `prefers-reduced-motion` support.
  - Typography: Space Grotesk, Plus Jakarta Sans, and JetBrains Mono.
- **Diabetes Risk Predictor (`Predictor` Tab)**
  - Synchronized sliders and numeric inputs for 8 diagnostic biomarkers with reference ranges.
  - 1-click presets (**Healthy**, **Borderline**, **High Risk**).
  - Animated SVG gradient risk gauge with rolling percentage counter, **Chart.js** biomarker radar comparison chart, and tailored clinical/lifestyle recommendations.
  - Strict preprocessing parity: median imputation for physiological zeros (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) and Z-score standardization at both training and inference time.
- **Login Screen & Personal Health Dashboard (`Dashboard` Tab)**
  - Split-screen **Sign In / Create Account / Continue as Guest** overlay with demo autofill pills:
    - **Patient Demo:** `patient@dianet.ai` / `DiaNet#2026`
    - **Clinician Demo:** `doctor@dianet.ai` / `Clinic#2026`
  - Stateless **HMAC-SHA256** signed `HttpOnly` cookies (`dianet_session`) and **PBKDF2-HMAC-SHA256** salted password hashes (serverless-friendly).
  - KPI cards, **Chart.js** Risk Probability Trend line chart, saved prediction history table (scoped per account in browser `localStorage`), 1-click reload into Predictor, clear history, and JSON export.
- **AI Chatbot (`AI Chatbot` Tab & Floating Quick-Chat Drawer)**
  - Proxies `POST https://api.openai.com/v1/chat/completions` through `POST /api/chat` (keeps `OPENAI_API_KEY` strictly server-side).
  - Optional patient-context grounding, model selector (`gpt-4o-mini`, `gpt-4o`, `gpt-4.1-mini`, `gpt-4.1`), live API details panel, and real token/latency telemetry.
  - Supports an optional in-memory session-only key (`X-OpenAI-API-Key`) and a clearly labeled **DiaNet Built-in Clinical Guide** fallback when no API key is configured.
  - Strict calls without `allow_fallback: true` fail closed with HTTP `503 API_KEY_NOT_CONFIGURED`.
- **Neural Model Inspector (`Neural Model` Tab)**
  - Dynamically displays holdout metrics, confusion matrix, layer topology (`8 → 32 → 16 → 8 → 1`), and per-engine feature importances matching the actually loaded runtime engine.

---

## Holdout Model Performance (154 Stratified Test Samples)

Dataset: **Pima Indians Diabetes Dataset** (`768` records; `614` train / `154` test).

| Runtime Engine | Accuracy | ROC-AUC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch Deep MLP** (Local) | 74.0% | 0.8144 | 65.9% | 53.7% | 0.5918 |
| **NumPy MLP** (Vercel) | 74.7% | 0.8011 | 64.2% | 63.0% | 0.6355 |

---

## API Endpoints

| Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the DiaNet single-page dashboard |
| `POST` | `/api/predict` | Runs median imputation, scaling, and neural inference |
| `GET` | `/api/model-info` | Returns active engine metrics, confusion matrix, and feature importances |
| `GET` | `/api/sample-data` | Returns Healthy, Borderline, and High Risk preset profiles |
| `GET` | `/api/chat/status` | Returns ChatGPT API configuration details (never exposes keys) |
| `POST` | `/api/chat` | OpenAI ChatGPT proxy (with optional `allow_fallback` local guide) |
| `POST` | `/api/auth/login` | Authenticates demo credentials and sets signed `HttpOnly` cookie |
| `POST` | `/api/auth/register` | Creates a stateless demo profile session |
| `POST` | `/api/auth/guest` | Starts a guest explorer session |
| `GET` | `/api/auth/me` | Verifies active cookie or Bearer session token |
| `POST` | `/api/auth/logout` | Clears the session cookie |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Optional: install `torch`, `scikit-learn`, and `pandas` locally to retrain the PyTorch model via `python model/train.py`.)*

### 2. Optional Environment Variables (`.env`)
Copy `.env.example` to `.env` and configure:
- `OPENAI_API_KEY` — Enables live ChatGPT API responses ([OpenAI API Keys](https://platform.openai.com/api-keys))
- `OPENAI_MODEL` — Default model (`gpt-4o-mini`)
- `DIANET_SESSION_SECRET` — Recommended random secret for signing auth cookies in production

### 3. Run Locally
```bash
python run.py
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

### 4. Run Tests
```bash
python test_app.py
node --check app/static/js/app.js
```

---

## Disclaimer

DiaNet is an educational and clinical decision-support demonstration only. It is **not** a substitute for professional medical advice, diagnosis, or treatment. Auth and scan history are demo-scoped (no external user database is connected).
