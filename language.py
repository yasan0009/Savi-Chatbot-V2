import re
import unicodedata


SINGLISH_WORDS = {
    "mata", "mama", "mage", "oyata",
    "kohomada", "mokakda", "monawada",
    "amarui", "karanna", "karanne",
    "puluwanda", "puluwan", "ba",
    "salli", "gana", "ekata", "eke",
    "danaganna", "kiyanna", "udaw"
}



# Extended Romanized Sinhala vocabulary.
SINGLISH_WORDS = set(SINGLISH_WORDS).union({
    "mata", "ekak", "ekata", "eke",
    "ganna", "karanna", "karaganna",
    "digatama", "thiyenawa", "tiyenawa",
    "hithenawa", "hitenawa", "nathi",
    "nethi", "jeewithe", "jeevithe",
    "jivithe", "jeewithaya", "jeevithaya",
    "marenna", "marennna",
    "kawru", "katha", "amarui",
    "kohomada", "gedara", "wenna",
    "jeewath", "epa"
})


def detect_language(text):

    # Standardise Unicode representation
    text = unicodedata.normalize("NFC", text)

    # Sinhala Unicode range
    sinhala = any(
        "\u0D80" <= char <= "\u0DFF"
        for char in text
    )

    # Tamil Unicode range
    tamil = any(
        "\u0B80" <= char <= "\u0BFF"
        for char in text
    )

    if sinhala and tamil:
        return "Mixed"

    if sinhala:
        return "Sinhala"

    if tamil:
        return "Tamil"

    # Identify Singlish using complete words
    words = set(re.findall(r"[a-z]+", text.lower()))

    matches = words.intersection(SINGLISH_WORDS)

    if len(matches) >= 2:
        return "Singlish"

    return "English"


if __name__ == "__main__":

    print("Savi Language Detection Test")

    while True:

        question = input("\nEnter text: ")

        if question.lower() == "exit":
            break

        language = detect_language(question)

        print("Detected language:", language)
