import json
import requests
import numpy as np
import unicodedata

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

KNOWLEDGE_FILE = BASE_DIR / "knowledge_base" / "resources.json"
VECTOR_DIR = BASE_DIR / "vector_store"

EMBED_URL = "http://127.0.0.1:11434/api/embed"
EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 110
OVERLAP = 22


# Load knowledge resources
def load_resources():

    with open(KNOWLEDGE_FILE, encoding="utf-8") as file:
        return json.load(file)


# Clean text
def clean_text(text):

    text = unicodedata.normalize("NFC", text)

    return " ".join(text.split())


# Divide documents into smaller chunks
def chunk_text(text):

    words = clean_text(text).split()
    chunks = []

    step = CHUNK_SIZE - OVERLAP

    for start in range(0, len(words), step):

        end = start + CHUNK_SIZE

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        if end >= len(words):
            break

    return chunks


# Process documents and preserve metadata
def process_documents(resources):

    chunks = []

    for resource in resources:

        parts = chunk_text(resource["text"])

        for number, part in enumerate(parts, start=1):

            chunk = {
                **resource,
                "chunk_id": f'{resource["id"]}:{number}',
                "text": part
            }

            chunks.append(chunk)

    return chunks


# Generate numerical embeddings using Ollama
def embed_texts(texts, prefix="search_document"):

    payload = {
        "model": EMBED_MODEL,
        "input": [
            f"{prefix}: {text}"
            for text in texts
        ]
    }

    response = requests.post(
        EMBED_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    vectors = np.array(
        response.json()["embeddings"],
        dtype=np.float32
    )

    # L2 normalisation
    norms = np.linalg.norm(
        vectors, axis=1, keepdims=True
    )

    if np.any(norms == 0):
        raise ValueError("Zero-length embedding detected")

    return vectors / norms


# Build and save the vector store
def build_index():

    resources = load_resources()
    chunks = process_documents(resources)

    texts = [
        chunk["title"] + "\n" + chunk["text"]
        for chunk in chunks
    ]

    print("Generating embeddings...")

    vectors = embed_texts(texts)

    VECTOR_DIR.mkdir(exist_ok=True)

    np.save(
        VECTOR_DIR / "vectors.npy",
        vectors
    )

    with open(
        VECTOR_DIR / "chunks.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nVector store created successfully!")
    print("Total documents:", len(resources))
    print("Total chunks:", len(chunks))
    print("Embedding model:", EMBED_MODEL)
    print("Embedding dimensions:", vectors.shape[1])
    print("Vector matrix shape:", vectors.shape)


if __name__ == "__main__":
    build_index()
