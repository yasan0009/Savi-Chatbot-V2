import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


folder = Path("evaluation/run_20270101_204045")

with (folder / "summary.csv").open() as file:
    summary = list(csv.DictReader(file))

with (folder / "results.json").open(
    encoding="utf-8"
) as file:
    records = json.load(file)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

colors = ["#94A3B8", "#4584C5", "#24816B"]

names = [
    "Raw semantic",
    "Normalized semantic",
    "Ontology-enhanced"
]

methods = ["raw", "normalized", "hybrid"]


# Figure 1: Comparative performance

metrics = [
    "Top1_accuracy_pct",
    "Hit_at_3_pct",
    "Precision_pct",
    "Recall_pct",
    "Out_of_domain_rejection_pct"
]

labels = [
    "Top-1 Accuracy",
    "Hit@3",
    "Precision",
    "Recall",
    "OOD Rejection"
]

x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(13, 6))

for i, item in enumerate(summary):

    values = [
        float(item[metric])
        for metric in metrics
    ]

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=names[i],
        color=colors[i]
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        fontsize=9,
        padding=3
    )

ax.set_xticks(x, labels)
ax.set_ylabel("Performance (%)")
ax.set_ylim(0, 115)

ax.set_title(
    "Savi V2 - Comparative Retrieval Performance",
    fontweight="bold"
)

ax.legend(loc="upper center",
          bbox_to_anchor=(0.5, -0.10),
          ncol=3)

ax.grid(axis="y", alpha=0.2)
fig.tight_layout()

fig.savefig(
    folder / "01_retrieval_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 2: Performance by language

languages = [
    "English", "Sinhala", "Tamil", "Singlish"
]

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(languages))

for i, method in enumerate(methods):

    values = []

    for language in languages:

        subset = [
            row for row in records
            if row["expected_language"] == language
            and row["expected"]
        ]

        correct = sum(
            bool(row[method])
            and row[method][0] in row["expected"]
            for row in subset
        )

        values.append(
            100 * correct / len(subset)
        )

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        color=colors[i],
        label=names[i]
    )

    ax.bar_label(
        bars,
        fmt="%.0f%%",
        padding=3
    )

ax.set_xticks(x, languages)
ax.set_ylim(0, 115)
ax.set_ylabel("Top-1 Accuracy (%)")
ax.set_title(
    "Retrieval Performance by Language",
    fontweight="bold"
)

ax.legend(loc="upper center",
          bbox_to_anchor=(0.5, -0.10),
          ncol=3)

ax.grid(axis="y", alpha=0.2)
fig.tight_layout()

fig.savefig(
    folder / "02_language_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Figure 3: Relevant versus irrelevant evidence

relevant = []
irrelevant = []

for method in methods:

    correct = 0
    incorrect = 0

    for row in records:

        expected = set(row["expected"])
        retrieved = set(row[method])

        correct += len(retrieved & expected)
        incorrect += len(retrieved - expected)

    relevant.append(correct)
    irrelevant.append(incorrect)

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    names,
    relevant,
    color="#24816B",
    label="Labelled relevant"
)

bars2 = ax.bar(
    names,
    irrelevant,
    bottom=relevant,
    color="#CB8B4A",
    label="Not labelled relevant"
)

ax.bar_label(bars1, label_type="center")
ax.bar_label(
    bars2,
    labels=[str(v) if v else "" for v in irrelevant],
    label_type="center"
)

ax.set_ylabel("Retrieved Resource Count")
ax.set_title(
    "Effect of Ontology Filtering on Evidence Selection",
    fontweight="bold"
)

ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    folder / "03_evidence_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# Print diagnostic information.

print("=" * 60)
print("SAVI V2 - EVALUATION VISUALIZATION")
print("=" * 60)

print("\nLanguage detection mismatches:")

for row in records:

    if (
        row["expected_language"].lower()
        != row["detected_language"].lower()
    ):

        print("Test:", row["test_id"])
        print("Query:", row["query"])
        print("Expected:", row["expected_language"])
        print("Detected:", row["detected_language"])

print("\nOntology retrieval misses:")

for row in records:

    if row["expected"] and not (
        set(row["expected"]) & set(row["hybrid"])
    ):

        print("Test:", row["test_id"])
        print("Normalized query:", row["normalized_query"])
        print("Expected:", row["expected"])
        print("Retrieved:", row["hybrid"])

print("\nThree evaluation charts generated.")
print("Output directory:", folder)
print("=" * 60)
