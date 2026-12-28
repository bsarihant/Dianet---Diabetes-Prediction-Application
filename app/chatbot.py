import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

from app.schemas import (
    ChatRequest,
    ChatResponse,
    ChatStatusResponse,
    ChatUsage,
    PatientContext,
)

# Load .env safely without overriding existing OS / Vercel environment variables.
# Tracks whether OPENAI_API_KEY originated from process env vs .env file (never reads/logs value).
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_KEY_SOURCE_HINT = "server_env" if os.getenv("OPENAI_API_KEY", "").strip() else "not_set"

try:
    from dotenv import load_dotenv

    for _env_path in (os.path.join(BASE_DIR, ".env"), os.path.expanduser("~/.env")):
        if os.path.exists(_env_path):
            load_dotenv(dotenv_path=_env_path, override=False)
            if _KEY_SOURCE_HINT == "not_set" and os.getenv("OPENAI_API_KEY", "").strip():
                _KEY_SOURCE_HINT = "dotenv_file"
except ImportError:
    pass

PROVIDER_NAME = "OpenAI ChatGPT API"
API_VERSION = "v1 (Chat Completions)"
DEFAULT_API_BASE = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
AVAILABLE_MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"]
DEFAULT_TEMPERATURE = 0.4
MAX_COMPLETION_TOKENS = 700
DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_HISTORY_MESSAGES = 20
SETUP_DOCS_URL = "https://platform.openai.com/api-keys"
PLACEHOLDER_KEYS = {"your_openai_api_key_here", "sk-your-key-here", "changeme"}


class ChatbotError(Exception):
    """Structured error raised by the ChatGPT API integration."""

    def __init__(self, status_code: int, code: str, message: str, hint: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.hint = hint


def _get_api_key() -> str:
    value = os.getenv("OPENAI_API_KEY", "").strip()
    if not value or value.lower() in PLACEHOLDER_KEYS:
        return ""
    return value


def _get_api_base() -> str:
    base = os.getenv("OPENAI_API_BASE", DEFAULT_API_BASE).strip().rstrip("/")
    return base or DEFAULT_API_BASE


def _get_chat_endpoint() -> str:
    return f"{_get_api_base()}/chat/completions"


def _get_default_model() -> str:
    return os.getenv("OPENAI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def _get_available_models() -> List[str]:
    default_model = _get_default_model()
    models = list(AVAILABLE_MODELS)
    if default_model not in models:
        models.insert(0, default_model)
    return models


def _get_timeout_seconds() -> float:
    raw = os.getenv("OPENAI_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)).strip()
    try:
        parsed = float(raw)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    return max(5.0, min(60.0, parsed))


def _is_reasoning_model(model_name: str) -> bool:
    lowered = model_name.lower()
    return lowered.startswith(("o1", "o3", "o4", "gpt-5"))


def _get_key_source() -> str:
    if not _get_api_key():
        return "not_set"
    return _KEY_SOURCE_HINT if _KEY_SOURCE_HINT != "not_set" else "server_env"


def get_chat_status() -> ChatStatusResponse:
    """Return live configuration status and technical details for the ChatGPT API."""
    configured = bool(_get_api_key())
    return ChatStatusResponse(
        configured=configured,
        provider=PROVIDER_NAME,
        endpoint=_get_chat_endpoint(),
        proxy_endpoint="/api/chat",
        default_model=_get_default_model(),
        available_models=_get_available_models(),
        api_version=API_VERSION,
        auth_method="Bearer token via Authorization header (server-side only)",
        env_var_name="OPENAI_API_KEY",
        model_env_var_name="OPENAI_MODEL",
        key_source=_get_key_source(),
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        temperature=DEFAULT_TEMPERATURE,
        timeout_seconds=_get_timeout_seconds(),
        max_history_messages=MAX_HISTORY_MESSAGES,
        features=[
            "Multi-turn conversation memory",
            "Live DiaNet biomarker & risk-score grounding",
            "Neural network architecture & metric Q&A",
            "Real token usage & latency telemetry",
            "Server-side API key isolation (never exposed to browser)",
        ],
        setup_docs_url=SETUP_DOCS_URL,
        disclaimer=(
            "DiaNet AI Assistant provides educational and clinical decision-support "
            "information generated via OpenAI's ChatGPT API. It is not a substitute "
            "for professional medical advice, diagnosis, or treatment."
        ),
    )


def build_system_prompt(
    patient_context: Optional[PatientContext],
    model_metrics: Optional[Dict[str, Any]],
) -> str:
    """Build a grounded system prompt including DiaNet model details and optional patient context."""
    sections = [
        "You are **DiaNet AI Assistant**, a knowledgeable, empathetic clinical-education chatbot "
        "embedded inside the DiaNet Diabetes Risk Predictor web application, powered by the OpenAI ChatGPT API.",
        (
            "Guidelines:\n"
            "- Answer questions clearly using structured Markdown (concise headings, bullet points, bold key metrics).\n"
            "- Ground answers in evidence-based diabetes education (e.g., ADA fasting glucose, HbA1c, OGTT, BMI, blood pressure, insulin resistance).\n"
            "- Never claim to diagnose, prescribe medication, or replace a licensed physician.\n"
            "- Advise urgent medical care if the user describes severe acute symptoms (e.g., extreme thirst with vomiting, confusion, chest pain, very high blood glucose).\n"
            "- When asked about the DiaNet app or ChatGPT API, explain the exact architecture and integration accurately."
        ),
    ]

    if model_metrics:
        engine = model_metrics.get("engine", "Multi-Layer Perceptron (ANN)")
        acc = model_metrics.get("accuracy")
        roc_auc = model_metrics.get("roc_auc")
        precision = model_metrics.get("precision")
        recall = model_metrics.get("recall")
        f1 = model_metrics.get("f1_score")
        train_n = model_metrics.get("train_samples", 614)
        test_n = model_metrics.get("test_samples", 154)

        metric_parts = []
        if acc is not None:
            metric_parts.append(f"Accuracy {acc * 100:.1f}%")
        if roc_auc is not None:
            metric_parts.append(f"ROC-AUC {roc_auc:.4f}")
        if precision is not None:
            metric_parts.append(f"Precision {precision * 100:.1f}%")
        if recall is not None:
            metric_parts.append(f"Recall {recall * 100:.1f}%")
        if f1 is not None:
            metric_parts.append(f"F1 {f1:.4f}")

        metrics_line = ", ".join(metric_parts) if metric_parts else "Metrics unavailable"
        sections.append(
            "DiaNet Neural Network Details:\n"
            f"- Engine: {engine}\n"
            "- Dataset: Pima Indians Diabetes Dataset (768 records; 8 clinical features; median imputation for physiological zeros + Z-score standardization)\n"
            f"- Split: {train_n} train / {test_n} stratified test samples\n"
            "- Topology: Input(8) -> Dense(32, BatchNorm, ReLU, Dropout 0.2) -> Dense(16, ReLU, Dropout 0.1) -> Dense(8, ReLU) -> Output(1, Sigmoid)\n"
            "- Loss / Optimizer: Binary Cross-Entropy / Adam with L2 weight decay\n"
            f"- Latest Test Metrics: {metrics_line}"
        )

    sections.append(
        "ChatGPT API Integration Details:\n"
        f"- Provider: {PROVIDER_NAME} ({API_VERSION})\n"
        f"- Upstream Endpoint: POST {_get_chat_endpoint()}\n"
        "- Backend Proxy: POST /api/chat (keeps OPENAI_API_KEY strictly server-side)\n"
        f"- Default Model: {_get_default_model()} (selectable: {', '.join(_get_available_models())})\n"
        f"- Parameters: max_completion_tokens={MAX_COMPLETION_TOKENS}, temperature={DEFAULT_TEMPERATURE} (omitted for reasoning models), timeout={_get_timeout_seconds():.0f}s"
    )

    if patient_context and (patient_context.biomarkers or patient_context.prediction):
        ctx_lines = ["Current Patient Snapshot Shared From DiaNet Predictor:"]
        if patient_context.biomarkers:
            b = patient_context.biomarkers
            ctx_lines.extend([
                f"- Fasting Glucose: {b.glucose} mg/dL",
                f"- Body Mass Index (BMI): {b.bmi} kg/m²",
                f"- Diastolic Blood Pressure: {b.blood_pressure} mm Hg",
                f"- 2-Hour Serum Insulin: {b.insulin} µU/mL",
                f"- Age: {b.age} years",
                f"- Pregnancies: {b.pregnancies}",
                f"- Triceps Skin Thickness: {b.skin_thickness} mm",
                f"- Diabetes Pedigree Function (genetic index): {b.diabetes_pedigree_function}",
            ])
        if patient_context.prediction:
            p = patient_context.prediction
            ctx_lines.append(
                f"- DiaNet Risk Prediction: {p.percentage}% ({p.risk_level}, "
                f"binary class={p.prediction}, confidence={p.confidence_score}%, model={p.model_version})"
            )
            if p.features_analysis:
                statuses = "; ".join(
                    f"{f.name}: {f.status} ({f.impact} impact)" for f in p.features_analysis
                )
                ctx_lines.append(f"- Biomarker Classifications: {statuses}")
            if p.recommendations:
                recs = " | ".join(p.recommendations)
                ctx_lines.append(f"- Rule-Based Guidance Shown: {recs}")
        ctx_lines.append(
            "Use these exact numbers when the user asks about 'my result', 'my risk', or 'my biomarkers'."
        )
        sections.append("\n".join(ctx_lines))

    return "\n\n".join(sections)


def _extract_reply_text(data: Dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise ChatbotError(
            status_code=502,
            code="EMPTY_RESPONSE",
            message="The ChatGPT API returned no completion choices.",
        )

    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        joined = "\n".join(p for p in parts if p).strip()
        if joined:
            return joined

    raise ChatbotError(
        status_code=502,
        code="EMPTY_CONTENT",
        message="The ChatGPT API returned an empty message.",
    )


def _sanitize_key(raw_key: Optional[str]) -> str:
    value = (raw_key or "").strip()
    if not value or len(value) > 256 or value.lower() in PLACEHOLDER_KEYS:
        return ""
    return value


def _extract_error_message(
    response: httpx.Response,
    fallback: str,
    active_key: Optional[str] = None,
) -> str:
    try:
        payload = response.json()
        err = payload.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            msg = err["message"].strip()
            # Never reflect potential secrets back to client
            for secret in (active_key or "", _get_api_key()):
                if secret and secret in msg:
                    msg = msg.replace(secret, "[REDACTED]")
            return msg[:300]
    except Exception:
        pass
    return fallback


def _build_biomarker_summary_lines(patient_context: Optional[PatientContext]) -> List[str]:
    lines: List[str] = []
    if not patient_context:
        return lines

    if patient_context.prediction:
        p = patient_context.prediction
        lines.append(
            f"**Predicted Risk:** **{p.percentage}%** — **{p.risk_level}** "
            f"(confidence `{p.confidence_score}%`, model `{p.model_version}`)"
        )

    if patient_context.biomarkers:
        b = patient_context.biomarkers
        lines.append(
            f"**Shared Biomarkers:** Glucose **{b.glucose} mg/dL**, BMI **{b.bmi} kg/m²**, "
            f"Diastolic BP **{b.blood_pressure} mm Hg**, 2-hr Insulin **{b.insulin} µU/mL**, "
            f"Age **{b.age} yrs**, Pregnancies **{b.pregnancies}**, "
            f"Skin Thickness **{b.skin_thickness} mm**, Pedigree **{b.diabetes_pedigree_function}**"
        )

    if patient_context.prediction and patient_context.prediction.features_analysis:
        elevated = [
            f"- **{f.name}:** `{f.value} {f.unit}` — *{f.status}* ({f.impact} impact; optimal `{f.optimal_range}`)"
            for f in patient_context.prediction.features_analysis
            if f.impact in ("Moderate", "High")
        ]
        if elevated:
            lines.append("### Markers Contributing Most to Risk\n" + "\n".join(elevated))
        else:
            lines.append("All analyzed biomarkers are currently within normal/low-impact reference ranges.")

    return lines


def _build_local_fallback_reply(
    user_text: str,
    patient_context: Optional[PatientContext],
    model_metrics: Optional[Dict[str, Any]],
) -> str:
    q = user_text.lower()
    sections: List[str] = []
    summary_lines = _build_biomarker_summary_lines(patient_context)

    asks_risk = any(k in q for k in ("risk", "score", "result", "predict", "probability", "my level", "my diabetes", "biomarker", "reading", "glucose", "bmi", "insulin", "pressure", "bp", "pedigree"))
    asks_lifestyle = any(k in q for k in ("diet", "food", "eat", "meal", "carb", "sugar", "exercise", "workout", "walk", "weight", "lifestyle", "prevent", "lower", "reduce", "sleep", "stress", "habit", "tip", "step"))
    asks_tests = any(k in q for k in ("hba1c", "a1c", "ogtt", "test", "diagnos", "fasting", "screening", "threshold", "range", "normal", "prediabet", "pre-diabet", "mg/dl"))
    asks_symptoms = any(k in q for k in ("symptom", "sign", "thirst", "urinat", "fatigue", "tired", "blur", "dizzy", "emergency", "doctor", "urgent", "dka"))
    asks_ann = any(k in q for k in ("neural", "network", "mlp", "ann", "architect", "layer", "accuracy", "auc", "roc", "confusion", "precision", "recall", "f1", "dataset", "pima", "train", "model", "dianet", "how does"))
    asks_api = any(k in q for k in ("chatgpt", "openai", "api", "key", "token", "endpoint", "env", "vercel", "connect", "setup", "gpt"))

    # 1. Patient risk / biomarker interpretation
    if asks_risk and summary_lines:
        sections.append("### Your Current DiaNet Risk Summary\n" + "\n\n".join(summary_lines))
        if patient_context and patient_context.prediction and patient_context.prediction.recommendations:
            recs = "\n".join(f"- {r}" for r in patient_context.prediction.recommendations)
            sections.append("### Personalized Next Steps\n" + recs)
    elif asks_risk:
        sections.append(
            "### Understanding Your DiaNet Risk Score\n"
            "- **Low Risk (< 30%):** Biomarkers are predominantly within healthy metabolic ranges.\n"
            "- **Moderate Risk (30%–59%):** One or more markers approach pre-diabetic thresholds — preventive lifestyle changes and routine screening are advisable.\n"
            "- **High Risk (≥ 60%):** Elevated likelihood based on dataset patterns — schedule a clinical **HbA1c**, **FPG**, or **OGTT** test.\n\n"
            "Run a prediction on the **Predictor** tab with **Share Patient Context** enabled to get a tailored breakdown of your exact readings."
        )

    # 2. Diagnostic tests & ADA thresholds
    if asks_tests:
        sections.append(
            "### Key Diabetes Screening Tests (General ADA Reference)\n"
            "- **Fasting Plasma Glucose (FPG):** Normal `< 100 mg/dL` | Prediabetes `100–125 mg/dL` | Diabetes `≥ 126 mg/dL` (repeat test confirms)\n"
            "- **HbA1c (3-month average):** Normal `< 5.7%` | Prediabetes `5.7%–6.4%` | Diabetes `≥ 6.5%`\n"
            "- **2-Hour OGTT (75 g glucose load):** Normal `< 140 mg/dL` | Prediabetes `140–199 mg/dL` | Diabetes `≥ 200 mg/dL`\n"
            "- **Why DiaNet alone isn't a diagnosis:** DiaNet estimates statistical risk from 8 features — always confirm with lab testing through a physician."
        )

    # 3. Lifestyle & prevention guidance
    if asks_lifestyle:
        sections.append(
            "### Evidence-Based Lifestyle & Risk-Reduction Steps\n"
            "- **Nutrition:** Emphasize non-starchy vegetables, legumes, high-fiber whole grains, lean proteins, and healthy unsaturated fats. Cut back on sugary drinks and refined carbohydrates.\n"
            "- **Physical Activity:** Aim for **≥ 150 minutes/week** of moderate aerobic activity (e.g., brisk walking) plus **2 resistance-training sessions/week**. A 10–15 minute walk after meals helps blunt glucose spikes.\n"
            "- **Weight Management:** For overweight/elevated BMI, a sustained **5%–7%** weight reduction meaningfully improves insulin sensitivity.\n"
            "- **Sleep & Stress:** Target **7–8 hours** of consistent sleep; chronic stress and poor sleep raise cortisol and fasting glucose.\n"
            "- **Blood Pressure & Lipids:** Monitor diastolic/systolic BP, limit excess sodium, and discuss annual checkups with your clinician."
        )

    # 4. Symptoms & when to seek care
    if asks_symptoms:
        sections.append(
            "### Warning Symptoms & When to Seek Care\n"
            "- **Common signs to discuss with a doctor:** Frequent urination, excessive thirst, unexplained weight loss, persistent fatigue, blurred vision, slow-healing cuts, or tingling in hands/feet.\n"
            "- **Seek urgent medical care** for severe symptoms such as vomiting with abdominal pain, fruity-smelling breath, rapid breathing, confusion, chest pain, or dangerously high glucose readings."
        )

    # 5. DiaNet neural network details
    if asks_ann:
        metrics_line = "Accuracy **74.0%**, ROC-AUC **0.8144**"
        engine = "PyTorch Deep MLP / NumPy MLP"
        train_n, test_n = 614, 154
        if model_metrics:
            engine = model_metrics.get("engine", engine)
            train_n = model_metrics.get("train_samples", train_n)
            test_n = model_metrics.get("test_samples", test_n)
            parts = []
            if model_metrics.get("accuracy") is not None:
                parts.append(f"Accuracy **{model_metrics['accuracy'] * 100:.1f}%**")
            if model_metrics.get("roc_auc") is not None:
                parts.append(f"ROC-AUC **{model_metrics['roc_auc']:.4f}**")
            if model_metrics.get("precision") is not None:
                parts.append(f"Precision **{model_metrics['precision'] * 100:.1f}%**")
            if model_metrics.get("recall") is not None:
                parts.append(f"Recall **{model_metrics['recall'] * 100:.1f}%**")
            if model_metrics.get("f1_score") is not None:
                parts.append(f"F1 **{model_metrics['f1_score']:.4f}**")
            if parts:
                metrics_line = ", ".join(parts)

        sections.append(
            "### How DiaNet's Neural Network Works\n"
            f"- **Engine:** `{engine}` (NumPy fallback keeps Vercel serverless fast and lightweight)\n"
            f"- **Dataset:** Pima Indians Diabetes Dataset (768 records; `{train_n}` train / `{test_n}` stratified test split)\n"
            "- **Preprocessing:** Median imputation for invalid clinical zeros (Glucose, BP, Skin Thickness, Insulin, BMI) + Z-score standardization\n"
            "- **Architecture:** `Input(8) → Dense(32, BatchNorm, ReLU, Dropout 0.2) → Dense(16, ReLU, Dropout 0.1) → Dense(8, ReLU) → Output(1, Sigmoid)`\n"
            "- **Training:** Binary Cross-Entropy (BCE) loss with Adam / mini-batch gradient descent & L2 regularization\n"
            f"- **Test Performance:** {metrics_line}"
        )

    # 6. ChatGPT API integration details
    if asks_api:
        sections.append(
            "### ChatGPT API Integration Details\n"
            f"- **Provider:** {PROVIDER_NAME} (`{API_VERSION}`)\n"
            f"- **Upstream Endpoint:** `POST {_get_chat_endpoint()}`\n"
            "- **DiaNet Proxy Route:** `POST /api/chat` (status: `GET /api/chat/status`)\n"
            f"- **Default Model:** `{_get_default_model()}` (selectable: {', '.join(f'`{m}`' for m in _get_available_models())})\n"
            f"- **Parameters:** `max_completion_tokens={MAX_COMPLETION_TOKENS}`, `temperature={DEFAULT_TEMPERATURE}` (auto-omitted for reasoning models), `timeout={_get_timeout_seconds():.0f}s`\n"
            "- **How to enable live ChatGPT:** Open the **API Details** panel to paste a temporary session key (kept in browser memory only), **or** set `OPENAI_API_KEY` in Vercel Project Settings → Environment Variables and redeploy."
        )

    # Default helpful overview for general/unmatched questions
    if not sections:
        intro = [
            "### DiaNet Built-in Clinical Guide\n"
            "I'm currently answering in **Built-in Guide mode** (no OpenAI API key is connected yet), so I can give you instant, accurate guidance on:"
        ]
        intro.append(
            "- **Your current risk score & biomarkers** (*\"Explain my risk score\"*)\n"
            "- **Lifestyle, diet & exercise tips** (*\"How can I lower diabetes risk?\"*)\n"
            "- **Lab screening tests** (*\"Difference between HbA1c, FPG, and OGTT?\"*)\n"
            "- **Symptoms & red flags** (*\"What symptoms should I watch for?\"*)\n"
            "- **Neural network architecture & metrics** (*\"How does DiaNet ANN work?\"*)\n"
            "- **ChatGPT API setup details** (*\"How is the ChatGPT API connected?\"*)"
        )
        if summary_lines:
            intro.append("### Quick Snapshot of Your Loaded Profile\n" + summary_lines[0])
        intro.append(
            "For full open-ended **ChatGPT** answers, open **API Details** to enter a session-only OpenAI API key or configure `OPENAI_API_KEY` on Vercel."
        )
        sections.extend(intro)

    sections.append(
        "*Note: Educational information only — not a medical diagnosis. Please consult a qualified healthcare professional for personal medical advice.*"
    )
    return "\n\n".join(sections)


async def send_chat_completion(
    chat_request: ChatRequest,
    model_metrics: Optional[Dict[str, Any]] = None,
    session_api_key: Optional[str] = None,
) -> ChatResponse:
    """Send a conversation to OpenAI's Chat Completions API (or local guide if fallback requested)."""
    server_key = _get_api_key()
    clean_session_key = _sanitize_key(session_api_key)

    if server_key:
        api_key = server_key
        key_source = _get_key_source()
    elif clean_session_key:
        api_key = clean_session_key
        key_source = "session_header"
    else:
        api_key = ""
        key_source = "not_set"

    context_to_use = chat_request.patient_context if chat_request.include_context else None
    context_used = bool(
        context_to_use and (context_to_use.biomarkers or context_to_use.prediction)
    )

    if not api_key:
        if chat_request.allow_fallback:
            start_local = time.perf_counter()
            last_user_msg = next(
                (m.content for m in reversed(chat_request.messages) if m.role == "user"),
                "",
            )
            reply_text = _build_local_fallback_reply(last_user_msg, context_to_use, model_metrics)
            elapsed_ms = int((time.perf_counter() - start_local) * 1000)
            return ChatResponse(
                reply=reply_text,
                model="dianet-guide-v1",
                response_id=None,
                finish_reason="local_guide",
                usage=ChatUsage(),
                latency_ms=elapsed_ms,
                provider="DiaNet Built-in Clinical Guide",
                endpoint="/api/chat (local fallback)",
                context_used=context_used,
                timestamp=datetime.now(timezone.utc).isoformat(),
                source="local_fallback",
                key_source="not_set",
                notice=(
                    "Built-in DiaNet Guide response (OPENAI_API_KEY is not configured yet). "
                    "Add a key in API Details or Vercel Environment Variables for live ChatGPT responses."
                ),
            )

        raise ChatbotError(
            status_code=503,
            code="API_KEY_NOT_CONFIGURED",
            message="ChatGPT API key is not configured on the server yet.",
            hint=(
                "Set the OPENAI_API_KEY environment variable locally in a .env file, "
                "add it in Vercel Project Settings (Environment Variables), or enter a "
                "session-only key in the API Details panel."
            ),
        )

    allowed_models = _get_available_models()
    selected_model = (chat_request.model or _get_default_model()).strip()
    if selected_model not in allowed_models:
        raise ChatbotError(
            status_code=400,
            code="INVALID_MODEL",
            message=f"Model '{selected_model}' is not in the allowed list.",
            hint=f"Allowed models: {', '.join(allowed_models)}",
        )

    system_prompt = build_system_prompt(context_to_use, model_metrics)
    trimmed_history = chat_request.messages[-MAX_HISTORY_MESSAGES:]
    messages_payload = [{"role": "system", "content": system_prompt}] + [
        {"role": msg.role, "content": msg.content} for msg in trimmed_history
    ]

    endpoint = _get_chat_endpoint()
    payload: Dict[str, Any] = {
        "model": selected_model,
        "messages": messages_payload,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
    }
    if not _is_reasoning_model(selected_model):
        payload["temperature"] = DEFAULT_TEMPERATURE

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    start_time = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=_get_timeout_seconds()) as client:
            response = await client.post(endpoint, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise ChatbotError(
            status_code=504,
            code="UPSTREAM_TIMEOUT",
            message="The ChatGPT API request timed out. Please try again.",
            hint=f"Current timeout is {_get_timeout_seconds():.0f}s.",
        ) from exc
    except httpx.RequestError as exc:
        raise ChatbotError(
            status_code=502,
            code="UPSTREAM_NETWORK_ERROR",
            message="Could not reach the OpenAI ChatGPT API.",
            hint="Verify server internet connectivity and OPENAI_API_BASE configuration.",
        ) from exc

    latency_ms = int((time.perf_counter() - start_time) * 1000)

    if response.status_code == 401:
        raise ChatbotError(
            status_code=401,
            code="INVALID_API_KEY",
            message=_extract_error_message(
                response, "OpenAI rejected the configured API key.", active_key=api_key
            ),
            hint="Verify OPENAI_API_KEY is valid and active at https://platform.openai.com/api-keys.",
        )
    if response.status_code == 403:
        raise ChatbotError(
            status_code=403,
            code="ACCESS_DENIED",
            message=_extract_error_message(
                response, "Access to the requested OpenAI model was denied.", active_key=api_key
            ),
            hint="Check your OpenAI project permissions and model access.",
        )
    if response.status_code == 404:
        raise ChatbotError(
            status_code=404,
            code="MODEL_NOT_FOUND",
            message=_extract_error_message(
                response, f"Model '{selected_model}' was not found.", active_key=api_key
            ),
            hint="Switch to a supported model such as gpt-4o-mini.",
        )
    if response.status_code == 429:
        raise ChatbotError(
            status_code=429,
            code="RATE_LIMITED",
            message=_extract_error_message(
                response,
                "OpenAI rate limit or billing quota was exceeded.",
                active_key=api_key,
            ),
            hint="Wait briefly and retry, or check your OpenAI API billing quota.",
        )
    if response.status_code >= 400:
        raise ChatbotError(
            status_code=502,
            code="UPSTREAM_API_ERROR",
            message=_extract_error_message(
                response,
                f"OpenAI API returned HTTP {response.status_code}.",
                active_key=api_key,
            ),
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise ChatbotError(
            status_code=502,
            code="INVALID_UPSTREAM_JSON",
            message="Received malformed JSON from the OpenAI API.",
        ) from exc

    reply_text = _extract_reply_text(data)
    raw_usage = data.get("usage") or {}
    choices = data.get("choices") or [{}]

    return ChatResponse(
        reply=reply_text,
        model=str(data.get("model") or selected_model),
        response_id=data.get("id"),
        finish_reason=choices[0].get("finish_reason"),
        usage=ChatUsage(
            prompt_tokens=raw_usage.get("prompt_tokens"),
            completion_tokens=raw_usage.get("completion_tokens"),
            total_tokens=raw_usage.get("total_tokens"),
        ),
        latency_ms=latency_ms,
        provider=PROVIDER_NAME,
        endpoint=endpoint,
        context_used=context_used,
        timestamp=datetime.now(timezone.utc).isoformat(),
        source="openai",
        key_source=key_source,
        notice=None,
    )
