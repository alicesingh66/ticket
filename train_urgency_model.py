import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.preprocessing import preprocess_text

# ================= PATH SETUP =================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "ai_dev_assignment_tickets_complex_1000.xls"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "urgency_model.pkl")

# ================= LOAD DATA =================
df = pd.read_excel(DATA_PATH, engine="xlrd")

df = df.dropna(subset=["urgency_level"])
df["ticket_text"] = df["ticket_text"].fillna("")

df["clean_text"] = df["ticket_text"].apply(preprocess_text)

# ================= TRAIN MODEL =================
X = df["clean_text"]
y = df["urgency_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000)),
    ("clf", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

# ================= SAVE MODEL =================
joblib.dump(model, MODEL_PATH)
print("✅ Urgency model saved at:", MODEL_PATH)
