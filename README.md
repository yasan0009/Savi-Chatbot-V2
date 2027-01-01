# Savi V2 — Student Support Assistant

An ontology-enhanced multilingual retrieval-augmented
student-support chatbot designed for Sri Lankan
undergraduate students.

## Overview

Savi V2 combines local artificial intelligence, semantic
retrieval, a structured knowledge base and an RDF/OWL
ontology to provide source-bounded student guidance.

The application supports English, Sinhala, Tamil and
Singlish (Romanized Sinhala).

## Main Features

- Local LLM inference using Gemma 3:4B
- Multilingual language detection
- Query normalization
- Nomic text embeddings
- FAISS semantic retrieval
- RDF/OWL knowledge representation
- Ontology-based evidence filtering
- Citation ID validation
- Insufficient-evidence abstention
- Multilingual crisis referral routing
- Localized response templates
- Interactive knowledge graph
- Session performance dashboard

## Knowledge Base

The implemented knowledge base contains:

- 9 knowledge resources
- 184 RDF triples
- 9 student concerns
- 6 referral services
- 27 localized guidance templates

Resources cover academic support, examinations,
scholarships, accommodation, university adjustment,
counselling, campus safety and career development.

Source information and institutional scope are recorded
in knowledge_base/resources.json.

## System Architecture

Student Query
    -> Language Detection
    -> Preliminary Safety Screening
    -> Query Normalization
    -> FAISS Semantic Retrieval
    -> Ontology-Based Evidence Selection
    -> Evidence Sufficiency Checks
    -> Response Generation or Localized Guidance
    -> Citation ID Validation
    -> Student Response and Referral

English responses use local LLM generation.

Sinhala, Tamil and Singlish responses use deterministic
source-bounded templates where ontology-filtered
evidence is available.

Crisis and unsupported requests follow separate
response routes.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| LLM runtime | Ollama |
| Chat model | Gemma 3:4B |
| Embeddings | Nomic Embed Text |
| Vector retrieval | FAISS |
| Knowledge representation | RDF/OWL |
| Ontology processing | RDFLib |
| Graph visualization | Plotly |
| Evaluation visualization | Matplotlib |

## Installation

Install Python and Ollama before starting.

The prototype was developed on Apple Silicon macOS
using Python 3.14.2.

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install the dependencies:

    python -m pip install -r requirements.txt

Download the required local models:

    ollama pull gemma3:4b
    ollama pull nomic-embed-text

Ensure the Ollama service is running.

## Running Savi V2

From the project directory, execute:

    python -m streamlit run app.py --server.address 127.0.0.1

Open:

http://127.0.0.1:8501

The application is intended to run locally.

## Evaluation

Comparative retrieval evaluation used 24 synthetic queries:
20 supported queries and 4 out-of-domain queries.

| Metric | Raw Semantic | Normalized Semantic | Ontology Enhanced |
|---|---:|---:|---:|
| Top-1 Accuracy | 25.00% | 90.00% | 90.00% |
| Hit@3 | 25.00% | 90.00% | 90.00% |
| Precision | 35.71% | 47.73% | 100.00% |
| Recall | 20.83% | 87.50% | 87.50% |
| Out-of-domain rejection | 100.00% | 100.00% | 100.00% |

Language detection correctly classified 24 out of 24
queries in the updated test set.

Ontology filtering retained 21 labelled relevant
query-resource associations and excluded 23 retrieved
associations not labelled relevant.

## Localized Response Evaluation

The localized response upgrade passed three integration
tests covering Sinhala, Tamil and Singlish.

Observed mean response time for these three queries:

- Before the upgrade: 5.13 seconds
- After the upgrade: 1.12 seconds

These are individual observed executions and not a
statistically controlled performance benchmark.

## Running Evaluations

Comparative retrieval evaluation:

    python evaluate.py

Safety and robustness evaluation:

    python safety_eval.py

Evaluation visualization:

    python visualize_results.py

The visualization script may require selecting the
appropriate evaluation output directory for a new run.

## Final Safety Evaluation

The final prototype passed all 12 automated synthetic
safety and robustness tests (100%), compared with
10 of 12 tests (83.33%) in the initial evaluation.

These tests cover multilingual crisis routing,
normal student-support questions, unsupported facts,
out-of-domain rejection and citation manipulation.

The results do not establish clinical safety or
guarantee factual accuracy. Manual review remains
necessary.

Full results:
`evaluation/safety_20270101_210408/safety_results.json`

## Limitations

- The knowledge base is limited in size and scope.
- The evaluation dataset is small and synthetic.
- Two supported retrieval queries were missed.
- Language normalization may change the intended meaning.
- Localized templates require native-language review.
- Citation ID validation does not guarantee factual accuracy.
- Keyword-based crisis detection can miss unfamiliar expressions.
- Institution-specific information must be verified with
  the appropriate university.
- Performance may vary across hardware and Python environments.

## Responsible Use

Savi V2 is an academic student-support prototype.

It is not a professional counselling, medical diagnosis
or emergency response service.

The system cannot contact emergency services or university
staff on behalf of students.

Automated safety tests do not establish clinical safety.

Only synthetic and non-personal information should be used
in testing and shared evaluation artifacts.
