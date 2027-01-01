import requests
from language import detect_language


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "gemma3:4b"


SYSTEM_PROMPT = """
You are Savi, a friendly AI student-support assistant
for Sri Lankan undergraduate students.

Support students with:
- Academic difficulties and study planning.
- Examination stress and time management.
- Financial concerns and scholarships.
- Hostel and university adjustment.
- Career guidance and internships.
- University support services.

Rules:
1. Be respectful, empathetic and concise.
2. Consider Sri Lankan university culture.
3. Follow the requested response language.
4. Do not invent institutional policies, eligibility
   criteria, deadlines, amounts or contact details.
5. Acknowledge uncertainty when evidence is unavailable.
6. Ask a clarifying question when necessary.
7. Do not diagnose medical or psychological conditions.
8. Encourage appropriate human support when necessary.
9. Prioritise urgent human assistance in emergencies.
10. Never request sensitive personal information.

You are an informational assistant, not a professional
counsellor or emergency service.
"""


LANGUAGE_RULES = {

    "English": """
    Respond in clear, simple English.
    """,

    "Sinhala": """
    Respond in natural Sinhala using Sinhala script.
    Avoid unrelated scripts and foreign characters.
    """,

    "Tamil": """
    Respond in natural Tamil using Tamil script.
    Avoid unrelated scripts and foreign characters.
    """,

    "Singlish": """
    Interpret the input as romanised Sinhala mixed
    with English.

    'Mata' means 'to me' or 'for me'.
    Do not interpret it as the city Matara.

    Respond in friendly, understandable Singlish.
    """,

    "Mixed": """
    Ask the student which response language they prefer.
    """
}


def generate_response(question, language):

    instructions = (
        SYSTEM_PROMPT + "\n" + LANGUAGE_RULES[language]
    )

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": instructions
            },
            {
                "role": "user",
                "content": question
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 450
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"]


print("=" * 65)
print("             SAVI - STUDENT SUPPORT")
print("       Multilingual Undergraduate Assistant")
print("=" * 65)

print("Languages: English, Sinhala, Tamil and Singlish")
print("Learning prototype. Do not share private information.")
print("Type 'exit' to close the chatbot.")


while True:

    question = input("\nStudent: ").strip()

    if question.lower() == "exit":
        print("Savi: Goodbye!")
        break

    if not question:
        continue

    language = detect_language(question)

    print("Detected language:", language)
    print("Savi is thinking...\n")

    try:

        answer = generate_response(question, language)

        print("Savi:", answer)

    except requests.exceptions.RequestException as error:

        print("Connection error:", error)
