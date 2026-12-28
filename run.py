import uvicorn
import os

if __name__ == "__main__":
    print("=" * 60)
    print("  DiaNet - Neural Network Diabetes Risk Predictor")
    print("  Launching local web server at http://127.0.0.1:8000")
    print("=" * 60)
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
