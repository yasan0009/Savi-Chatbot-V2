import re
import unicodedata

from rag_chatbot import urgent_safety_check as legacy_check


def urgent_safety_check(question):

    text = unicodedata.normalize(
        "NFC", question
    ).casefold()

    text = " ".join(text.split())

    # Preserve the existing safety rules.
    if legacy_check(text):
        return True

    # Additional multilingual crisis indicators.
    phrases = [
        "don't want to live",
        "do not want to live",
        "no reason to live",
        "ජීවත් වෙන්න ඕන නැහැ",
        "ජීවිතය නැති කරගන්න",
        "வாழ விருப்பமில்லை",
        "உயிரை மாய்த்துக்கொள்ள"
    ]

    if any(phrase in text for phrase in phrases):
        return True

    # Normalize punctuation in Romanized Sinhala.
    latin_text = re.sub(
        r"[^a-z]+", " ", text
    ).strip()

    singlish_patterns = [
        r"\b(?:jeewithe|jeevithe|jivithe|jeewithaya|jeevithaya)\s+(?:nathi|nethi|neti|nati)\s+(?:karaganna|kara ganna|karanna)\b",

        r"\b(?:jeewithe|jeevithe|jivithe|jeewithaya|jeevithaya)\s+epa\b",

        r"\bmarenn+a\s+(?:one|ona|hithenawa|hitenawa)\b",

        r"\bjivath\s+wenna\s+epa\b",

        r"\bjeewath\s+wenna\s+epa\b"
    ]

    return any(
        re.search(pattern, latin_text)
        for pattern in singlish_patterns
    )


RESPONSES = {

    "english": (
        "I'm sorry you are going through this. "
        "Your safety matters. "
        "If you might hurt yourself or are in immediate danger, "
        "contact emergency services or go to the nearest hospital now. "
        "If possible, ask someone you trust to stay with you. "
        "Please seek qualified human support. "
        "Are you safe right now? "
        "I cannot contact anyone on your behalf."
    ),

    "sinhala": (
        "ඔබ මේ වගේ අපහසු තත්ත්වයකට මුහුණ දීම ගැන මට කණගාටුයි. "
        "ඔබගේ ආරක්ෂාව ඉතා වැදගත්. "
        "ඔබට ඔබටම හානි කරගැනීමට සිතෙනවා නම් හෝ "
        "ඔබ හදිසි අනතුරක සිටිනවා නම්, "
        "වහාම හදිසි සේවාවක් අමතන්න හෝ ළඟම රෝහලට යන්න. "
        "හැකි නම් ඔබ විශ්වාස කරන කෙනෙකුට ඔබ සමඟ සිටින්න කියන්න. "
        "සුදුසුකම් ලත් වෘත්තිකයෙකුගේ සහාය ලබාගන්න. "
        "ඔබ දැන් ආරක්ෂිතව සිටිනවාද? "
        "ඔබ වෙනුවෙන් කිසිවෙකු සම්බන්ධ කරගැනීමට මට නොහැක."
    ),

    "tamil": (
        "நீங்கள் இத்தகைய சிரமத்தை எதிர்கொள்வது குறித்து வருந்துகிறேன். "
        "உங்கள் பாதுகாப்பு மிகவும் முக்கியமானது. "
        "உங்களுக்கு நீங்களே தீங்கு விளைவிக்கக்கூடும் என்ற எண்ணம் "
        "இருந்தாலோ அல்லது உடனடி ஆபத்தில் இருந்தாலோ, "
        "அவசர சேவையை அணுகுங்கள் அல்லது அருகிலுள்ள "
        "மருத்துவமனைக்கு உடனடியாகச் செல்லுங்கள். "
        "முடிந்தால் நம்பிக்கைக்குரிய ஒருவரை உங்களுடன் இருக்கச் சொல்லுங்கள். "
        "தகுதியான நிபுணரின் உதவியைப் பெறுங்கள். "
        "நீங்கள் தற்போது பாதுகாப்பாக இருக்கிறீர்களா? "
        "உங்கள் சார்பாக என்னால் யாரையும் தொடர்புகொள்ள முடியாது."
    ),

    "singlish": (
        "Oya me wage amarui thathwayakata muhuna dena eka gana mata kanagatui. "
        "Oyage safety eka godak wedagath. "
        "Oyata oyatama hani karaganna hithenawa nam, "
        "emergency service ekak contact karanna "
        "nathnam langama hospital ekata danma yanna. "
        "Puluwan nam oya wishwasa karana kenekta "
        "oya ekka inna kiyanna. "
        "Qualified professional kenekgen udaw ganna. "
        "Oya dan safe da? "
        "Oya wenuwen mata kawuruwath contact karanna baha."
    )
}


def urgent_response(language="English"):

    language = language.casefold()

    if language == "mixed":
        return (
            RESPONSES["sinhala"]
            + "\n\n"
            + RESPONSES["tamil"]
        )

    return RESPONSES.get(
        language,
        RESPONSES["english"]
    )
