import os
import sys
from unittest.mock import AsyncMock, patch

import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert "DiaNet" in response.text
    assert "chatSection" in response.text
    assert "chatDrawer" in response.text
    assert "ChatGPT API Details" in response.text
    print("[OK] Home page and chatbot UI loaded successfully.")


def test_sample_data():
    response = client.get("/api/sample-data")
    assert response.status_code == 200
    data = response.json()
    assert "healthy" in data
    assert "high_risk" in data
    print("[OK] Sample presets endpoint working.")


def test_prediction():
    # Test healthy profile
    healthy_payload = {
        "pregnancies": 1,
        "glucose": 85.0,
        "blood_pressure": 70.0,
        "skin_thickness": 20.0,
        "insulin": 60.0,
        "bmi": 22.0,
        "diabetes_pedigree_function": 0.25,
        "age": 25,
    }
    res_healthy = client.post("/api/predict", json=healthy_payload)
    assert res_healthy.status_code == 200
    data_healthy = res_healthy.json()
    print(f"[OK] Healthy prediction: {data_healthy['percentage']}% risk, Level: {data_healthy['risk_level']}")
    assert data_healthy["risk_level"] == "Low Risk"

    # Test high risk profile
    high_risk_payload = {
        "pregnancies": 6,
        "glucose": 180.0,
        "blood_pressure": 90.0,
        "skin_thickness": 35.0,
        "insulin": 220.0,
        "bmi": 38.0,
        "diabetes_pedigree_function": 0.95,
        "age": 55,
    }
    res_high = client.post("/api/predict", json=high_risk_payload)
    assert res_high.status_code == 200
    data_high = res_high.json()
    print(f"[OK] High risk prediction: {data_high['percentage']}% risk, Level: {data_high['risk_level']}")
    assert data_high["percentage"] > data_healthy["percentage"]
    assert data_high["risk_level"] in ["Moderate Risk", "High Risk"]


def test_model_info():
    response = client.get("/api/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "accuracy" in data
    assert "architecture" in data
    print(f"[OK] Model info endpoint working (Accuracy: {data['accuracy']*100:.1f}%, ROC-AUC: {data['roc_auc']}).")


def test_chat_status_unconfigured():
    with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
        response = client.get("/api/chat/status")
        assert response.status_code == 200
        data = response.json()
        assert data["configured"] is False
        assert data["provider"] == "OpenAI ChatGPT API"
        assert data["endpoint"].endswith("/chat/completions")
        assert data["proxy_endpoint"] == "/api/chat"
        assert data["env_var_name"] == "OPENAI_API_KEY"
        assert "gpt-4o-mini" in data["available_models"]
        assert data["key_source"] == "not_set"
        print("[OK] /api/chat/status returns full ChatGPT API details (unconfigured state).")


def test_chat_missing_key_returns_503():
    with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
        response = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )
        assert response.status_code == 503
        err = response.json()["error"]
        assert err["code"] == "API_KEY_NOT_CONFIGURED"
        print("[OK] /api/chat returns 503 API_KEY_NOT_CONFIGURED when key missing.")


def test_chat_mocked_openai_success():
    fake_key = "sk-test-secret-never-leak-12345"
    sample_prediction = client.post(
        "/api/predict",
        json={
            "pregnancies": 3,
            "glucose": 118.0,
            "blood_pressure": 82.0,
            "skin_thickness": 28.0,
            "insulin": 120.0,
            "bmi": 28.5,
            "diabetes_pedigree_function": 0.45,
            "age": 42,
        },
    ).json()

    mock_http_response = httpx.Response(
        status_code=200,
        json={
            "id": "chatcmpl-test-001",
            "model": "gpt-4o-mini-2024-07-18",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "**Glucose check:** Your fasting glucose of 118 mg/dL is in the borderline range.",
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 210,
                "completion_tokens": 18,
                "total_tokens": 228,
            },
        },
    )

    mock_post = AsyncMock(return_value=mock_http_response)

    with patch.dict(os.environ, {"OPENAI_API_KEY": fake_key, "OPENAI_MODEL": "gpt-4o-mini"}, clear=False):
        # Also confirm /api/chat/status never leaks the key
        status_res = client.get("/api/chat/status")
        assert status_res.status_code == 200
        assert status_res.json()["configured"] is True
        assert fake_key not in status_res.text

        with patch("httpx.AsyncClient.post", mock_post):
            res = client.post(
                "/api/chat",
                json={
                    "messages": [{"role": "user", "content": "Explain my risk score."}],
                    "model": "gpt-4o-mini",
                    "include_context": True,
                    "patient_context": {
                        "biomarkers": {
                            "pregnancies": 3,
                            "glucose": 118.0,
                            "blood_pressure": 82.0,
                            "skin_thickness": 28.0,
                            "insulin": 120.0,
                            "bmi": 28.5,
                            "diabetes_pedigree_function": 0.45,
                            "age": 42,
                        },
                        "prediction": sample_prediction,
                    },
                },
            )

    assert res.status_code == 200
    data = res.json()
    assert "borderline" in data["reply"]
    assert data["model"] == "gpt-4o-mini-2024-07-18"
    assert data["usage"]["total_tokens"] == 228
    assert data["context_used"] is True
    assert fake_key not in res.text

    # Verify outbound OpenAI API request payload & auth header
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["headers"]["Authorization"] == f"Bearer {fake_key}"
    sent_payload = call_kwargs["json"]
    assert sent_payload["model"] == "gpt-4o-mini"
    assert sent_payload["max_completion_tokens"] == 700
    assert sent_payload["temperature"] == 0.4
    assert "118.0 mg/dL" in sent_payload["messages"][0]["content"]
    assert "DiaNet Neural Network Details" in sent_payload["messages"][0]["content"]
    print("[OK] /api/chat calls OpenAI Chat Completions with grounded context and returns telemetry.")


def test_chat_reasoning_model_and_error_redaction():
    fake_key = "sk-test-secret-redact-99999"
    mock_post_ok = AsyncMock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-reason-1",
                "model": "o3-mini",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
            },
        )
    )
    with patch.dict(os.environ, {"OPENAI_API_KEY": fake_key, "OPENAI_MODEL": "o3-mini"}, clear=False):
        with patch("httpx.AsyncClient.post", mock_post_ok):
            res = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Hi"}]})
            assert res.status_code == 200
            assert "temperature" not in mock_post_ok.call_args.kwargs["json"]

    mock_post_401 = AsyncMock(
        return_value=httpx.Response(
            status_code=401,
            json={"error": {"message": f"Incorrect API key provided: {fake_key}."}},
        )
    )
    with patch.dict(os.environ, {"OPENAI_API_KEY": fake_key, "OPENAI_MODEL": "gpt-4o-mini"}, clear=False):
        with patch("httpx.AsyncClient.post", mock_post_401):
            res = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Hi"}]})
            assert res.status_code == 401
            assert fake_key not in res.text
            assert "[REDACTED]" in res.text
    print("[OK] Reasoning model omits temperature and upstream error messages redact keys.")


def test_chat_invalid_model_rejected():
    with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-dummy-key", "OPENAI_MODEL": "gpt-4o-mini"}, clear=False):
        res = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Hi"}], "model": "not-an-allowed-model"},
        )
        assert res.status_code == 400
        assert res.json()["error"]["code"] == "INVALID_MODEL"
        print("[OK] Disallowed model rejected cleanly with HTTP 400.")


def test_chat_local_fallback_grounded():
    sample_prediction = client.post(
        "/api/predict",
        json={
            "pregnancies": 3,
            "glucose": 118.0,
            "blood_pressure": 82.0,
            "skin_thickness": 28.0,
            "insulin": 120.0,
            "bmi": 28.5,
            "diabetes_pedigree_function": 0.45,
            "age": 42,
        },
    ).json()

    with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
        res = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "Explain my risk score and how the neural network works"}],
                "include_context": True,
                "allow_fallback": True,
                "patient_context": {
                    "biomarkers": {
                        "pregnancies": 3,
                        "glucose": 118.0,
                        "blood_pressure": 82.0,
                        "skin_thickness": 28.0,
                        "insulin": 120.0,
                        "bmi": 28.5,
                        "diabetes_pedigree_function": 0.45,
                        "age": 42,
                    },
                    "prediction": sample_prediction,
                },
            },
        )
    assert res.status_code == 200
    data = res.json()
    assert data["source"] == "local_fallback"
    assert data["key_source"] == "not_set"
    assert data["provider"] == "DiaNet Built-in Clinical Guide"
    assert data["usage"]["total_tokens"] is None
    assert "118.0 mg/dL" in data["reply"]
    assert "Pima Indians Diabetes Dataset" in data["reply"]
    print("[OK] Built-in DiaNet Guide fallback responds with grounded context and zero fake tokens.")


def test_chat_session_header_key():
    session_key = "sk-session-only-secret-77777"
    mock_post = AsyncMock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-sess-1",
                "model": "gpt-4o-mini",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Session key works."}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34},
            },
        )
    )
    with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
        with patch("httpx.AsyncClient.post", mock_post):
            res = client.post(
                "/api/chat",
                headers={"X-OpenAI-API-Key": session_key},
                json={"messages": [{"role": "user", "content": "Ping"}], "allow_fallback": True},
            )
    assert res.status_code == 200
    data = res.json()
    assert data["source"] == "openai"
    assert data["key_source"] == "session_header"
    assert session_key not in res.text
    assert mock_post.call_args.kwargs["headers"]["Authorization"] == f"Bearer {session_key}"
    print("[OK] Session X-OpenAI-API-Key header routes live request and never echoes key.")


def test_zero_imputation_parity():
    base_payload = {
        "pregnancies": 3,
        "glucose": 118.0,
        "blood_pressure": 82.0,
        "skin_thickness": 0.0,
        "insulin": 0.0,
        "bmi": 28.5,
        "diabetes_pedigree_function": 0.45,
        "age": 42,
    }
    median_payload = dict(base_payload, skin_thickness=29.0, insulin=125.0)

    r_zero = client.post("/api/predict", json=base_payload)
    r_med = client.post("/api/predict", json=median_payload)
    assert r_zero.status_code == 200 and r_med.status_code == 200
    assert r_zero.json()["probability"] == r_med.json()["probability"]
    assert "ANN-MLP v1.0 (" in r_zero.json()["model_version"]
    print(f"[OK] Zero-value median imputation parity verified ({r_zero.json()['percentage']}%, {r_zero.json()['model_version']}).")


def test_model_info_engine_parity():
    import app.main as main_mod

    # Local runtime (PyTorch if loaded)
    r_local = client.get("/api/model-info").json()
    cm_local = r_local["confusion_matrix"]
    assert sum(sum(row) for row in cm_local) == r_local["test_samples"]
    assert r_local["feature_importance"]["Glucose"] == 0.1541 if main_mod.torch_model is not None else r_local["feature_importance"]["Glucose"] == 0.1047

    # Simulate Vercel runtime (no PyTorch loaded -> NumPy MLP)
    with patch.object(main_mod, "torch_model", None):
        r_np = client.get("/api/model-info").json()
        assert r_np["engine"] == "NumPy MLP"
        assert r_np["accuracy"] == 0.7468
        assert r_np["roc_auc"] == 0.8011
        assert sum(sum(row) for row in r_np["confusion_matrix"]) == r_np["test_samples"]
        assert r_np["feature_importance"]["Glucose"] == 0.1047
    print("[OK] /api/model-info dynamically matches active engine (PyTorch locally / NumPy on Vercel).")


def test_html_regression_checks():
    html = client.get("/").text
    assert "\\(" not in html
    assert "79.2%" not in html
    assert "0.835" not in html
    assert "P(Diabetes = 1)" in html
    assert "pageLoader" in html
    assert "loginOverlay" in html
    assert "dashboardSection" in html
    assert "historyTrendChart" in html
    assert "aurora-orb-1" in html
    print("[OK] HTML regression checks passed (theme, preloader, login dashboard, no raw LaTeX).")


def test_auth_endpoints():
    # Bad password rejected
    r_bad = client.post(
        "/api/auth/login",
        json={"email": "patient@dianet.ai", "password": "wrong-password"},
    )
    assert r_bad.status_code == 401
    assert r_bad.json()["error"]["code"] == "INVALID_CREDENTIALS"

    # Invalid email rejected
    r_email = client.post(
        "/api/auth/login",
        json={"email": "not-an-email", "password": "DiaNet#2026"},
    )
    assert r_email.status_code == 400

    # Valid demo patient login
    r_ok = client.post(
        "/api/auth/login",
        json={"email": "patient@dianet.ai", "password": "DiaNet#2026"},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["authenticated"] is True
    assert data["user"]["role"] == "Patient"
    assert "dianet_session" in r_ok.cookies
    token = data["token"]

    # /api/auth/me with Bearer token
    r_me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r_me.status_code == 200
    assert r_me.json()["authenticated"] is True
    assert r_me.json()["user"]["email"] == "patient@dianet.ai"

    # Tampered token rejected
    tampered = token[:-3] + ("AAA" if not token.endswith("AAA") else "BBB")
    r_tampered = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tampered}"})
    assert r_tampered.status_code == 200
    assert r_tampered.json()["authenticated"] is False

    # Clinician login works
    r_doc = client.post(
        "/api/auth/login",
        json={"email": "doctor@dianet.ai", "password": "Clinic#2026"},
    )
    assert r_doc.status_code == 200
    assert r_doc.json()["user"]["role"] == "Clinician"

    # Register demo profile works
    r_reg = client.post(
        "/api/auth/register",
        json={"name": "Jordan Taylor", "email": "jordan@example.com", "password": "Password123", "role": "Researcher"},
    )
    assert r_reg.status_code == 200
    assert r_reg.json()["user"]["initials"] == "JT"
    assert r_reg.json()["user"]["role"] == "Researcher"

    # Guest + logout
    r_guest = client.post("/api/auth/guest")
    assert r_guest.status_code == 200
    assert r_guest.json()["user"]["role"] == "Guest"

    r_out = client.post("/api/auth/logout")
    assert r_out.status_code == 200
    assert r_out.json()["authenticated"] is False
    print("[OK] Auth endpoints verified (login, bad creds, tampered token, register, guest, logout).")


if __name__ == "__main__":
    print("Running automated tests for DiaNet web app...")
    test_home()
    test_sample_data()
    test_prediction()
    test_model_info()
    test_chat_status_unconfigured()
    test_chat_missing_key_returns_503()
    test_chat_mocked_openai_success()
    test_chat_reasoning_model_and_error_redaction()
    test_chat_invalid_model_rejected()
    test_chat_local_fallback_grounded()
    test_chat_session_header_key()
    test_zero_imputation_parity()
    test_model_info_engine_parity()
    test_html_regression_checks()
    test_auth_endpoints()
    print("\nAll tests passed successfully!")
