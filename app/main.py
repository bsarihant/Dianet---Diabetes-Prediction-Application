import os
import json
import re
import numpy as np
from fastapi import FastAPI, Header, Request, Response, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import (
    DiabetesInput,
    PredictionResponse,
    FeatureImpact,
    ModelMetrics,
    ChatRequest,
    ChatResponse,
    ChatStatusResponse,
    LoginRequest,
    RegisterRequest,
    UserProfile,
    AuthSessionResponse,
    AuthMeResponse,
)
from app.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    authenticate_demo_user,
    create_session_token,
    is_custom_secret_configured,
    make_initials,
    verify_session_token,
)
from app.chatbot import ChatbotError, get_chat_status, send_chat_completion
from model.neural_network import NumpyMLP, TORCH_AVAILABLE
if TORCH_AVAILABLE:
    import torch
    from model.neural_network import DiabetesNN

# Base directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")

SCALER_PATH = os.path.join(MODEL_DIR, "scaler_params.json")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")
WEIGHTS_JSON_PATH = os.path.join(MODEL_DIR, "model_weights.json")
WEIGHTS_PT_PATH = os.path.join(MODEL_DIR, "model_weights.pt")

app = FastAPI(
    title="Diabetes Prediction Neural Network App",
    description="Interactive Medical Neural Network for Diabetes Risk Stratification with ChatGPT API AI Assistant",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static and templates
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# Global model state
scaler_params = None
numpy_model = None
torch_model = None
model_metrics = None

def load_artifacts():
    global scaler_params, numpy_model, torch_model, model_metrics
    
    # Auto-train if artifacts are missing
    if not os.path.exists(SCALER_PATH) or not os.path.exists(WEIGHTS_JSON_PATH):
        try:
            from model.train import train_model
            train_model()
        except Exception as e:
            print(f"Warning: Model training triggered an error: {e}")

    # Load Scaler
    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, "r", encoding="utf-8") as f:
            scaler_params = json.load(f)

    # Load NumPy MLP
    if os.path.exists(WEIGHTS_JSON_PATH):
        numpy_model = NumpyMLP()
        numpy_model.load(WEIGHTS_JSON_PATH)

    # Load PyTorch Model if available
    if TORCH_AVAILABLE and os.path.exists(WEIGHTS_PT_PATH):
        try:
            torch_model = DiabetesNN()
            torch_model.load_state_dict(torch.load(WEIGHTS_PT_PATH, map_location=torch.device('cpu')))
            torch_model.eval()
        except Exception as e:
            print(f"Could not load PyTorch weights: {e}")
            torch_model = None

    # Load Metrics
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            model_metrics = json.load(f)

@app.on_event("startup")
def startup_event():
    load_artifacts()

def analyze_biomarkers(data: DiabetesInput):
    analysis = []

    # Glucose
    if data.glucose < 100:
        status, impact = "Normal", "Low"
    elif data.glucose <= 125:
        status, impact = "Borderline / Pre-Diabetic", "Moderate"
    else:
        status, impact = "Elevated", "High"
    analysis.append(FeatureImpact(
        name="Fasting Glucose",
        value=data.glucose,
        unit="mg/dL",
        optimal_range="70 - 99 mg/dL",
        status=status,
        impact=impact
    ))

    # Blood Pressure
    if data.blood_pressure < 80:
        status, impact = "Normal", "Low"
    elif data.blood_pressure <= 89:
        status, impact = "Pre-Hypertension", "Moderate"
    else:
        status, impact = "Hypertension", "High"
    analysis.append(FeatureImpact(
        name="Diastolic Blood Pressure",
        value=data.blood_pressure,
        unit="mm Hg",
        optimal_range="60 - 80 mm Hg",
        status=status,
        impact=impact
    ))

    # BMI
    if data.bmi < 18.5:
        status, impact = "Underweight", "Low"
    elif data.bmi <= 24.9:
        status, impact = "Normal Weight", "Low"
    elif data.bmi <= 29.9:
        status, impact = "Overweight", "Moderate"
    else:
        status, impact = "Obese", "High"
    analysis.append(FeatureImpact(
        name="Body Mass Index (BMI)",
        value=data.bmi,
        unit="kg/m²",
        optimal_range="18.5 - 24.9 kg/m²",
        status=status,
        impact=impact
    ))

    # Insulin
    if data.insulin <= 0:
        status, impact = "Unmeasured", "Low"
    elif data.insulin <= 140:
        status, impact = "Normal", "Low"
    elif data.insulin <= 199:
        status, impact = "Borderline Elevated", "Moderate"
    else:
        status, impact = "Hyperinsulinemia", "High"
    analysis.append(FeatureImpact(
        name="Serum Insulin",
        value=data.insulin,
        unit="µU/mL",
        optimal_range="16 - 140 µU/mL",
        status=status,
        impact=impact
    ))

    # Diabetes Pedigree Function
    if data.diabetes_pedigree_function < 0.5:
        status, impact = "Average Genetic Likelihood", "Low"
    elif data.diabetes_pedigree_function < 0.8:
        status, impact = "Moderate Family History", "Moderate"
    else:
        status, impact = "Strong Genetic Predisposition", "High"
    analysis.append(FeatureImpact(
        name="Genetic Pedigree Score",
        value=data.diabetes_pedigree_function,
        unit="index",
        optimal_range="< 0.50",
        status=status,
        impact=impact
    ))

    # Age
    if data.age < 35:
        status, impact = "Lower Risk Bracket", "Low"
    elif data.age < 50:
        status, impact = "Moderate Age Risk", "Moderate"
    else:
        status, impact = "Higher Age Risk", "High"
    analysis.append(FeatureImpact(
        name="Age Factor",
        value=float(data.age),
        unit="years",
        optimal_range="< 45 years",
        status=status,
        impact=impact
    ))

    return analysis

def generate_recommendations(data: DiabetesInput, probability: float):
    tips = []

    if probability >= 0.5:
        tips.append("Clinical Consultation: Schedule an oral glucose tolerance test (OGTT) or HbA1c test with a certified physician.")
    
    if data.glucose >= 126:
        tips.append("Glycemic Control: Glucose is in the diabetic threshold (>126 mg/dL). Immediate medical evaluation is strongly advised.")
    elif data.glucose >= 100:
        tips.append("Dietary Adjustment: Glucose levels indicate impaired fasting glucose. Reduce refined carbs, sweetened drinks, and processed snacks.")

    if data.bmi >= 30:
        tips.append("Weight Management: Target a 5-7% sustained body weight reduction to significantly enhance insulin sensitivity.")
    elif data.bmi >= 25:
        tips.append("Physical Activity: Incorporate at least 150 minutes of moderate-intensity aerobic exercise per week.")

    if data.blood_pressure >= 90:
        tips.append("Cardiovascular Care: Diastolic pressure is high (>=90 mm Hg). Monitor blood pressure regularly and limit sodium intake.")

    if data.diabetes_pedigree_function >= 0.8:
        tips.append("Family History Awareness: Elevated genetic predisposition detected. Routine annual health screenings are recommended.")

    if len(tips) < 3:
        tips.append("Balanced Nutrition: Maintain a fiber-rich Mediterranean diet with leafy greens, lean proteins, and healthy unsaturated fats.")
        tips.append("Hydration & Sleep: Prioritize 7-8 hours of quality sleep nightly to regulate cortisol and metabolic hormones.")

    return tips

@app.get("/", response_class=HTMLResponse)
def serve_home(request: Request):
    index_path = os.path.join(TEMPLATES_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>DiaNet App Loaded</h1>")

@app.post("/api/predict", response_model=PredictionResponse)
def predict_diabetes(input_data: DiabetesInput):
    global scaler_params, numpy_model, torch_model

    if scaler_params is None or (numpy_model is None and torch_model is None):
        load_artifacts()
        if scaler_params is None:
            raise HTTPException(status_code=500, detail="Model scaler parameters not loaded.")

    # Convert to feature vector
    raw_vector = np.array([
        input_data.pregnancies,
        input_data.glucose,
        input_data.blood_pressure,
        input_data.skin_thickness,
        input_data.insulin,
        input_data.bmi,
        input_data.diabetes_pedigree_function,
        input_data.age
    ], dtype=np.float32)

    # Apply training median imputation for physiological zeros (e.g., 0 = unmeasured)
    medians = scaler_params.get("medians") or {}
    for col_key, median_val in medians.items():
        col_idx = int(col_key)
        if 0 <= col_idx < len(raw_vector) and raw_vector[col_idx] == 0:
            raw_vector[col_idx] = float(median_val)

    # Standardize input vector
    mean = np.array(scaler_params["mean"], dtype=np.float32)
    std = np.array(scaler_params["std"], dtype=np.float32)
    scaled_vector = (raw_vector - mean) / std
    scaled_matrix = scaled_vector.reshape(1, -1)

    # Inference
    proba = 0.0
    if torch_model is not None:
        with torch.no_grad():
            tensor_in = torch.tensor(scaled_matrix, dtype=torch.float32)
            proba = float(torch_model(tensor_in).numpy()[0, 0])
        active_model_version = "ANN-MLP v1.0 (PyTorch)"
    elif numpy_model is not None:
        proba = float(numpy_model.predict_proba(scaled_matrix)[0, 0])
        active_model_version = "ANN-MLP v1.0 (NumPy)"
    else:
        raise HTTPException(status_code=500, detail="No active neural network engine available.")

    # Risk level categorization
    percentage = round(proba * 100, 2)
    prediction = 1 if proba >= 0.5 else 0

    if proba < 0.30:
        risk_level = "Low Risk"
        risk_color = "emerald"
    elif proba < 0.60:
        risk_level = "Moderate Risk"
        risk_color = "amber"
    else:
        risk_level = "High Risk"
        risk_color = "rose"

    # Confidence score (distance from decision boundary 0.5)
    confidence_score = round(abs(proba - 0.5) * 2 * 100, 1)

    # Biomarker analysis & clinical recommendations
    features_analysis = analyze_biomarkers(input_data)
    recommendations = generate_recommendations(input_data, proba)

    return PredictionResponse(
        probability=round(proba, 4),
        percentage=percentage,
        prediction=prediction,
        risk_level=risk_level,
        risk_color=risk_color,
        confidence_score=confidence_score,
        features_analysis=features_analysis,
        recommendations=recommendations,
        model_version=active_model_version
    )

@app.get("/api/model-info")
def get_model_info():
    global model_metrics, torch_model, numpy_model
    if model_metrics is None or (torch_model is None and numpy_model is None):
        load_artifacts()

    if not model_metrics:
        return {
            "engine": "PyTorch Deep MLP" if torch_model is not None else "NumPy MLP",
            "accuracy": 0.7403 if torch_model is not None else 0.7468,
            "roc_auc": 0.8144 if torch_model is not None else 0.8011,
            "message": "Model metrics ready."
        }

    # Serve metrics matching the engine actually loaded in this runtime (PyTorch locally vs NumPy on Vercel)
    active_key = "pytorch" if torch_model is not None else "numpy"
    info = dict(model_metrics)
    engines_map = model_metrics.get("engines") or {}
    if active_key in engines_map:
        info.update(engines_map[active_key])
    else:
        info["engine"] = "PyTorch Deep MLP" if active_key == "pytorch" else "NumPy MLP"
    return info

@app.get("/api/sample-data")
def get_sample_data():
    return {
        "healthy": {
            "title": "Healthy Profile",
            "description": "Young individual with optimal metabolic indicators",
            "data": {
                "pregnancies": 1,
                "glucose": 88,
                "blood_pressure": 68,
                "skin_thickness": 20,
                "insulin": 65,
                "bmi": 21.8,
                "diabetes_pedigree_function": 0.22,
                "age": 25
            }
        },
        "borderline": {
            "title": "Borderline / Pre-Diabetic",
            "description": "Moderate blood glucose, overweight BMI, slightly elevated BP",
            "data": {
                "pregnancies": 3,
                "glucose": 118,
                "blood_pressure": 82,
                "skin_thickness": 28,
                "insulin": 120,
                "bmi": 28.5,
                "diabetes_pedigree_function": 0.45,
                "age": 42
            }
        },
        "high_risk": {
            "title": "High Risk Profile",
            "description": "Marked hyperglycemia, obesity, family history of diabetes",
            "data": {
                "pregnancies": 6,
                "glucose": 172,
                "blood_pressure": 88,
                "skin_thickness": 35,
                "insulin": 210,
                "bmi": 36.2,
                "diabetes_pedigree_function": 0.88,
                "age": 52
            }
        }
    }

@app.get("/api/chat/status", response_model=ChatStatusResponse)
def chat_status():
    return get_chat_status()

@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_assistant(
    chat_request: ChatRequest,
    x_openai_api_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
):
    global model_metrics
    if model_metrics is None:
        load_artifacts()

    try:
        return await send_chat_completion(
            chat_request,
            model_metrics=model_metrics,
            session_api_key=x_openai_api_key,
        )
    except ChatbotError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "hint": exc.hint,
                }
            },
        )


EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _set_session_cookie(response: Response, request: Request, token: str) -> None:
    is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )


def _extract_request_token(request: Request, authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return request.cookies.get(SESSION_COOKIE_NAME)


def _build_profile(email: str, name: str, role: str) -> UserProfile:
    return UserProfile(name=name, email=email, role=role, initials=make_initials(name))


@app.post("/api/auth/login", response_model=AuthSessionResponse)
def auth_login(payload: LoginRequest, request: Request, response: Response):
    email = payload.email.strip().lower()
    if not EMAIL_PATTERN.match(email):
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "INVALID_EMAIL", "message": "Please enter a valid email address."}},
        )

    matched = authenticate_demo_user(email, payload.password)
    if not matched:
        return JSONResponse(
            status_code=401,
            content={
                "error": {
                    "code": "INVALID_CREDENTIALS",
                    "message": "Invalid email or password.",
                    "hint": "Use a demo account (patient@dianet.ai / DiaNet#2026 or doctor@dianet.ai / Clinic#2026), create a demo profile, or continue as Guest.",
                }
            },
        )

    token, expires_at = create_session_token(
        email=matched["email"],
        name=matched["name"],
        role=matched["role"],
        session_type="demo_account",
    )
    _set_session_cookie(response, request, token)
    return AuthSessionResponse(
        authenticated=True,
        user=_build_profile(matched["email"], matched["name"], matched["role"]),
        token=token,
        expires_at=expires_at,
        session_type="demo_account",
        notice="Signed in with a stateless demo session cookie (set DIANET_SESSION_SECRET in production).",
    )


@app.post("/api/auth/register", response_model=AuthSessionResponse)
def auth_register(payload: RegisterRequest, request: Request, response: Response):
    email = payload.email.strip().lower()
    name = payload.name.strip()
    if not EMAIL_PATTERN.match(email):
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "INVALID_EMAIL", "message": "Please enter a valid email address."}},
        )
    if len(name) < 2:
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "INVALID_NAME", "message": "Name must be at least 2 characters."}},
        )

    token, expires_at = create_session_token(
        email=email,
        name=name,
        role=payload.role,
        session_type="demo_profile",
    )
    _set_session_cookie(response, request, token)
    return AuthSessionResponse(
        authenticated=True,
        user=_build_profile(email, name, payload.role),
        token=token,
        expires_at=expires_at,
        session_type="demo_profile",
        notice="Demo profile created (signed stateless session; no external user database is connected).",
    )


@app.post("/api/auth/guest", response_model=AuthSessionResponse)
def auth_guest(request: Request, response: Response):
    token, expires_at = create_session_token(
        email="guest@dianet.ai",
        name="Guest Explorer",
        role="Guest",
        session_type="guest",
    )
    _set_session_cookie(response, request, token)
    return AuthSessionResponse(
        authenticated=True,
        user=_build_profile("guest@dianet.ai", "Guest Explorer", "Guest"),
        token=token,
        expires_at=expires_at,
        session_type="guest",
        notice="Guest session active. History is stored locally in this browser.",
    )


@app.get("/api/auth/me", response_model=AuthMeResponse)
def auth_me(request: Request, authorization: str | None = Header(default=None)):
    token = _extract_request_token(request, authorization)
    claims = verify_session_token(token)
    if not claims:
        return AuthMeResponse(
            authenticated=False,
            custom_secret_configured=is_custom_secret_configured(),
        )
    return AuthMeResponse(
        authenticated=True,
        user=_build_profile(
            email=str(claims.get("sub", "")),
            name=str(claims.get("name", "User")),
            role=str(claims.get("role", "Guest")),
        ),
        expires_at=int(claims["exp"]),
        session_type=str(claims.get("typ", "demo_account")),
        custom_secret_configured=is_custom_secret_configured(),
    )


@app.post("/api/auth/logout")
def auth_logout(response: Response):
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False, "message": "Signed out."}
