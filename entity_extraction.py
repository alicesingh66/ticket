import re

complaint_keywords = [
    "broken", "late", "delay", "error", "refund",
    "damaged", "crash", "failed", "not working"
]

date_pattern = r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"

def extract_entities(text, product_list):
    text_lower = text.lower()

    products = [
    p for p in product_list
    if any(word in text_lower for word in p.lower().split())
    ]

    dates = re.findall(date_pattern, text)
    complaints = [kw for kw in complaint_keywords if kw in text_lower]

    return {
        "product": list(set(products)),
        "dates": dates,
        "complaint_keywords": complaints
    }
