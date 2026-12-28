from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any, Literal

class DiabetesInput(BaseModel):
    pregnancies: int = Field(..., ge=0, le=25, description="Number of times pregnant", example=2)
    glucose: float = Field(..., ge=0, le=350, description="Plasma glucose concentration (mg/dL)", example=120.0)
    blood_pressure: float = Field(..., ge=0, le=200, description="Diastolic blood pressure (mm Hg)", example=70.0)
    skin_thickness: float = Field(..., ge=0, le=120, description="Triceps skin fold thickness (mm)", example=25.0)
    insulin: float = Field(..., ge=0, le=1000, description="2-Hour serum insulin (mu U/ml)", example=85.0)
    bmi: float = Field(..., ge=10.0, le=80.0, description="Body mass index (weight in kg/(height in m)^2)", example=26.5)
    diabetes_pedigree_function: float = Field(..., ge=0.01, le=3.0, description="Diabetes pedigree function (genetic score)", example=0.35)
    age: int = Field(..., ge=1, le=120, description="Age in years", example=35)

class FeatureImpact(BaseModel):
    name: str
    value: float
    unit: str
    optimal_range: str
    status: str  # "Normal", "Borderline", "Elevated", "High"
    impact: str  # "Low", "Moderate", "High"

class PredictionResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    probability: float
    percentage: float
    prediction: int
    risk_level: str
    risk_color: str
    confidence_score: float
    features_analysis: List[FeatureImpact]
    recommendations: List[str]
    model_version: str

class ModelMetrics(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    confusion_matrix: List[List[int]]
    train_samples: int
    test_samples: int
    architecture: Dict[str, Any]
    feature_importance: Dict[str, float]

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)

class PatientContext(BaseModel):
    biomarkers: Optional[DiabetesInput] = None
    prediction: Optional[PredictionResponse] = None

class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., min_length=1, max_length=30)
    model: Optional[str] = Field(default=None, max_length=64)
    include_context: bool = True
    allow_fallback: bool = False
    patient_context: Optional[PatientContext] = None

class ChatUsage(BaseModel):
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None

class ChatResponse(BaseModel):
    reply: str
    model: str
    response_id: Optional[str] = None
    finish_reason: Optional[str] = None
    usage: ChatUsage
    latency_ms: int
    provider: str
    endpoint: str
    context_used: bool
    timestamp: str
    source: Literal["openai", "local_fallback"] = "openai"
    key_source: str = "server_env"
    notice: Optional[str] = None

class ChatStatusResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    configured: bool
    provider: str
    endpoint: str
    proxy_endpoint: str
    default_model: str
    available_models: List[str]
    api_version: str
    auth_method: str
    env_var_name: str
    model_env_var_name: str
    key_source: str
    max_completion_tokens: int
    temperature: float
    timeout_seconds: float
    max_history_messages: int
    features: List[str]
    setup_docs_url: str
    disclaimer: str

class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)

class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=6, max_length=128)
    role: Literal["Patient", "Clinician", "Researcher"] = "Patient"

class UserProfile(BaseModel):
    name: str
    email: str
    role: str
    initials: str

class AuthSessionResponse(BaseModel):
    authenticated: bool
    user: UserProfile
    token: str
    expires_at: int
    session_type: str
    notice: Optional[str] = None

class AuthMeResponse(BaseModel):
    authenticated: bool
    user: Optional[UserProfile] = None
    expires_at: Optional[int] = None
    session_type: Optional[str] = None
    custom_secret_configured: bool = False
