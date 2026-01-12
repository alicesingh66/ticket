from src.predict import analyze_ticket

sample_ticket = """
My Router X200 stopped working yesterday.
Internet down since 12/01/2025.
This is urgent, please fix ASAP.
"""

result = analyze_ticket(sample_ticket)
print(result)
