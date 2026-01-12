import os
import pandas as pd
import joblib

from src.preprocessing import preprocess_text
from src.entity_extraction import extract_entities

# ================= PATH SETUP =================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "ai_dev_assignment_tickets_complex_1000.xls"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

ISSUE_MODEL_PATH = os.path.join(MODEL_DIR, "issue_model.pkl")
URGENCY_MODEL_PATH = os.path.join(MODEL_DIR, "urgency_model.pkl")

# ================= LOAD MODELS =================
issue_model = joblib.load(ISSUE_MODEL_PATH)
urgency_model = joblib.load(URGENCY_MODEL_PATH)

# ================= LOAD PRODUCT LIST =================
df = pd.read_excel(DATA_PATH, engine="xlrd")
product_list = df["product"].dropna().unique().tolist()

# ================= PREDICTION FUNCTION =================
def analyze_ticket(ticket_text: str):
    clean_text = preprocess_text(ticket_text)

    issue = issue_model.predict([clean_text])[0]
    urgency = urgency_model.predict([clean_text])[0]

    entities = extract_entities(ticket_text, product_list)

    return {
        "issue_type": issue,
        "urgency_level": urgency,
        "entities": entities
    }
