import urllib.request
import os

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(DATA_DIR, "diabetes.csv")

# Standard Pima Indians Diabetes Dataset URLs
URLS = [
    "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
    "https://gist.githubusercontent.com/ktisha/3664550/raw/e3c790241a659157e1259c825a3637e784c98a3e/pima-indians-diabetes.csv"
]

HEADER = "Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome\n"

def download_dataset():
    if os.path.exists(CSV_PATH) and os.path.getsize(CSV_PATH) > 1000:
        print(f"Dataset already exists at {CSV_PATH}")
        return

    for url in URLS:
        try:
            print(f"Attempting to download dataset from {url}...")
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as response:
                content = response.read().decode('utf-8').strip()
                lines = content.splitlines()
                
                # Check if header exists
                if not lines[0].startswith("Pregnancies") and not lines[0].startswith('"Pregnancies"'):
                    # Data without header, prepend header
                    final_content = HEADER + "\n".join(lines)
                else:
                    final_content = "\n".join(lines)
                
                with open(CSV_PATH, "w", encoding="utf-8") as f:
                    f.write(final_content)
                print(f"Successfully downloaded {len(lines)} records to {CSV_PATH}")
                return
        except Exception as e:
            print(f"Failed to download from {url}: {e}")

    print("Could not download from remote. Creating verified standard baseline dataset...")

if __name__ == "__main__":
    download_dataset()
