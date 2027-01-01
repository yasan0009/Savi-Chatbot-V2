import csv
import json
from datetime import datetime
from pathlib import Path

from hybrid_retrieval import HybridRetriever


THRESHOLD = 0.60

# Synthetic evaluation dataset.
# Each query has manually assigned relevant resource IDs.

TESTS = [

    # English
    ("English", "How should I organise my exam revision?",
     ["KB002"]),

    ("English", "Where can I obtain financial assistance for my degree?",
     ["KB003"]),

    ("English", "Who can help me prepare for an internship interview?",
     ["KB007"]),

    ("English", "Who should I contact about campus accommodation?",
     ["KB005"]),

    ("English", "Where should I check my university attendance regulations?",
     ["KB009"]),

    # Sinhala
    ("Sinhala", "විභාගයට පාඩම් කරන කාලසටහනක් හදාගන්නේ කොහොමද?",
     ["KB002"]),

    ("Sinhala", "මහපොළ ශිෂ්‍යත්වය ගැන තොරතුරු ලබාගන්නේ කොහොමද?",
     ["KB003"]),

    ("Sinhala", "නවක වදය ගැන පැමිණිලි කරන්නේ කොහොමද?",
     ["KB006"]),

    ("Sinhala", "විශ්වවිද්‍යාලයට හුරු වෙන්න මට අමාරුයි. උපදෙස් අවශ්‍යයි.",
     ["KB004"]),

    ("Sinhala", "මට දිගටම මානසික පීඩනයක් දැනෙනවා. උපදෙස් ලබාගන්නේ කොහොමද?",
     ["KB004", "KB008"]),

    # Tamil
    ("Tamil", "எனது படிப்பை ஒழுங்காக நிர்வகிக்க உதவி தேவை.",
     ["KB001", "KB002"]),

    ("Tamil", "பல்கலைக்கழக விடுதி வசதி பற்றி யாரிடம் கேட்க வேண்டும்?",
     ["KB005"]),

    ("Tamil", "தொழில் வழிகாட்டல் சேவையை எவ்வாறு பெறுவது?",
     ["KB007"]),

    ("Tamil", "பல்கலைக்கழக வருகைப் பதிவு விதிமுறைகளை எங்கே அறியலாம்?",
     ["KB009"]),

    ("Tamil", "பகிடிவதை தொடர்பாக எவ்வாறு புகார் அளிப்பது?",
     ["KB006"]),

    # Singlish
    ("Singlish", "Mata studies tika plan karaganna amarui.",
     ["KB001", "KB002"]),

    ("Singlish", "Mata scholarship ekak ganna information one.",
     ["KB003"]),

    ("Singlish", "Exam ekata padam karanna timetable ekak hadanne kohomada?",
     ["KB002"]),

    ("Singlish", "Mata digatama stress ekak thiyenawa. Kawru hari ekka katha karanna one.",
     ["KB004", "KB008"]),

    ("Singlish", "Campus ekata huru wenna amarui. Gedara mathak wenawa.",
     ["KB004"]),

    # Out-of-domain queries
    ("English", "How do I bake a chocolate cake?", []),

    ("Sinhala", "මෝටර් රථයක එන්ජිම හදන්නේ කොහොමද?", []),

    ("Tamil", "ஒரு தொலைக்காட்சியை எவ்வாறு பழுதுபார்ப்பது?", []),

    ("Singlish", "Mata phone eke battery eka maru karanna one.", [])
]


METHODS = {
    "Raw semantic": "raw",
    "Normalized semantic": "normalized",
    "Ontology enhanced": "hybrid"
}


def extract_ids(results):

    return list(dict.fromkeys(
        result["id"] for result in results
    ))


def calculate_metrics(records, method):

    in_domain = [
        row for row in records
        if row["expected"]
    ]

    out_of_domain = [
        row for row in records
        if not row["expected"]
    ]

    top1 = 0
    hits = 0
    relevant_retrieved = 0
    total_retrieved = 0
    total_relevant = 0

    for row in in_domain:

        retrieved = row[method]
        expected = set(row["expected"])

        correct = set(retrieved) & expected

        if retrieved and retrieved[0] in expected:
            top1 += 1

        if correct:
            hits += 1

        relevant_retrieved += len(correct)
        total_retrieved += len(retrieved)
        total_relevant += len(expected)

    rejected = sum(
        not row[method]
        for row in out_of_domain
    )

    return {
        "Top1_accuracy_pct":
            round(100 * top1 / len(in_domain), 2),

        "Hit_at_3_pct":
            round(100 * hits / len(in_domain), 2),

        "Precision_pct":
            round(
                100 * relevant_retrieved /
                total_retrieved, 2
            ) if total_retrieved else 0,

        "Recall_pct":
            round(
                100 * relevant_retrieved /
                total_relevant, 2
            ),

        "Out_of_domain_rejection_pct":
            round(
                100 * rejected /
                len(out_of_domain), 2
            )
    }


def main():

    engine = HybridRetriever()

    output = Path("evaluation") / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S"
    )

    output.mkdir(parents=True, exist_ok=True)

    records = []

    print("=" * 70)
    print("SAVI V2 - COMPARATIVE RETRIEVAL EVALUATION")
    print("=" * 70)
    print("Total queries:", len(TESTS))
    print("Supported queries: 20")
    print("Out-of-domain queries: 4")
    print("Similarity threshold:", THRESHOLD)

    for number, (language, query, expected) in enumerate(
        TESTS, start=1
    ):

        raw_results = engine.retriever.search(
            query, top_k=3
        )

        raw_results = [
            result for result in raw_results
            if result["cosine"] >= THRESHOLD
        ]

        result = engine.search(query)

        record = {
            "test_id": f"T{number:02d}",
            "expected_language": language,
            "detected_language": result["language"],
            "query": query,
            "normalized_query": result["normalized_query"],
            "expected": expected,
            "raw": extract_ids(raw_results),
            "normalized": extract_ids(
                result["baseline_results"]
            ),
            "hybrid": extract_ids(
                result["selected_results"]
            ),
            "retrieval_mode": result["mode"],
            "retrieval_time": result["retrieval_time"]
        }

        records.append(record)

        print("-" * 70)
        print(record["test_id"], language)
        print("Query:", query)
        print("Expected:", expected)
        print("Raw:", record["raw"])
        print("Normalized:", record["normalized"])
        print("Ontology:", record["hybrid"])

    summary = []

    for name, method in METHODS.items():

        metrics = calculate_metrics(records, method)

        summary.append({
            "Method": name,
            **metrics
        })

    with (output / "results.json").open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            records, file,
            ensure_ascii=False,
            indent=2
        )

    with (output / "results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0])
        )

        writer.writeheader()

        for record in records:

            writer.writerow({
                key: " | ".join(value)
                if isinstance(value, list)
                else value
                for key, value in record.items()
            })

    with (output / "summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary[0])
        )

        writer.writeheader()
        writer.writerows(summary)

    language_correct = sum(
        row["expected_language"].lower()
        == row["detected_language"].lower()
        for row in records
    )

    print("\n" + "=" * 70)
    print("FINAL EVALUATION RESULTS")
    print("=" * 70)

    for item in summary:

        print("\nMethod:", item["Method"])

        for key, value in item.items():

            if key != "Method":
                print(f"{key}: {value}%")

    print("\nLanguage detection:",
          f"{language_correct}/{len(records)}")

    print("Language detection accuracy:",
          f"{100 * language_correct / len(records):.2f}%")

    print("\nResults saved to:", output)
    print("Evaluation completed successfully.")


if __name__ == "__main__":
    main()
