import time
import requests

from language import detect_language
from query_normalizer import normalize_query
from retrieval import VectorRetriever
from ontology_engine import OntologyEngine


TOP_K = 3
MIN_SIMILARITY = 0.60


class HybridRetriever:

    def __init__(self):

        self.retriever = VectorRetriever()

        self.ontology = OntologyEngine()

        self.backend = self.retriever.backend


    def search(self, question):

        start_time = time.perf_counter()

        language = detect_language(question)

        normalized_query = normalize_query(
            question,
            language
        )

        # Identify concerns using the original question.

        matches = self.ontology.identify_concerns(
            question
        )

        # Use the normalized query if no concern was
        # identified from the original question.

        if not matches:

            matches = self.ontology.identify_concerns(
                normalized_query
            )

        # Collect knowledge resources associated
        # with the identified ontology concerns.

        allowed_ids = set()

        referrals = set()

        for match in matches:

            allowed_ids.update(
                match["resource_ids"]
            )

            referrals.update(
                match["referrals"]
            )

        # Retrieve all available resources for ranking.

        candidates = self.retriever.search(
            normalized_query,
            top_k=len(self.retriever.chunks)
        )

        # Traditional semantic retrieval baseline.

        baseline_results = [
            result
            for result in candidates[:TOP_K]
            if result["cosine"] >= MIN_SIMILARITY
        ]

        # Ontology-constrained semantic retrieval.

        if allowed_ids:

            mode = "ONTOLOGY_FILTERED"

            filtered_results = [
                result
                for result in candidates
                if result["id"] in allowed_ids
                and result["cosine"] >= MIN_SIMILARITY
            ]

        else:

            mode = "SEMANTIC_FALLBACK"

            filtered_results = [
                result
                for result in candidates
                if result["cosine"] >= MIN_SIMILARITY
            ]

        selected_results = filtered_results[:TOP_K]

        # Record the resources excluded by filtering.

        selected_ids = {
            result["id"]
            for result in selected_results
        }

        excluded_results = [
            result
            for result in baseline_results
            if result["id"] not in selected_ids
        ]

        elapsed = time.perf_counter() - start_time

        return {

            "language": language,

            "normalized_query": normalized_query,

            "mode": mode,

            "ontology_matches": matches,

            "allowed_ids": sorted(allowed_ids),

            "referrals": sorted(referrals),

            "baseline_results": baseline_results,

            "selected_results": selected_results,

            "excluded_results": excluded_results,

            "status": (
                "EVIDENCE_FOUND"
                if selected_results
                else "ABSTAIN"
            ),

            "retrieval_time": elapsed

        }


def display_resources(resources):

    if not resources:

        print("No resources selected.")
        return

    for rank, resource in enumerate(
        resources,
        start=1
    ):

        print(
            f"{rank}. {resource['id']} - "
            f"{resource['title']}"
        )

        print(
            f"   Similarity: "
            f"{resource['cosine']:.4f}"
        )


def main():

    engine = HybridRetriever()

    stats = engine.ontology.statistics()

    print("=" * 65)
    print("       SAVI - ONTOLOGY-ENHANCED RETRIEVAL")
    print("=" * 65)

    print("Search backend:", engine.backend)

    print("RDF triples:", stats["triples"])

    print("Knowledge resources:", stats["resources"])

    print("Minimum similarity:", MIN_SIMILARITY)

    print("\nType 'exit' to close.")


    while True:

        question = input("\nStudent query: ").strip()

        if question.lower() == "exit":

            print("Hybrid retrieval engine closed.")
            break

        if not question:
            continue

        try:

            result = engine.search(question)

            print("\nLanguage:", result["language"])

            print(
                "Normalized query:",
                result["normalized_query"]
            )

            print("Retrieval mode:", result["mode"])

            print("\nONTOLOGY TRACE")
            print("-" * 50)

            if result["ontology_matches"]:

                for match in result["ontology_matches"]:

                    print(
                        "Concern:",
                        match["concern"]
                    )

                    print(
                        "Matched aliases:",
                        ", ".join(
                            match["matched_aliases"]
                        )
                    )

                    print(
                        "Graph resources:",
                        ", ".join(
                            match["resource_ids"]
                        )
                    )

            else:

                print("No ontology concerns matched.")

            print("\nBASELINE SEMANTIC RETRIEVAL")
            print("-" * 50)

            display_resources(
                result["baseline_results"]
            )

            print("\nONTOLOGY-ENHANCED RETRIEVAL")
            print("-" * 50)

            display_resources(
                result["selected_results"]
            )

            print("\nEXCLUDED BASELINE RESOURCES")
            print("-" * 50)

            display_resources(
                result["excluded_results"]
            )

            if result["referrals"]:

                print(
                    "\nRecommended referrals:",
                    ", ".join(result["referrals"])
                )

            print("\nStatus:", result["status"])

            print(
                f"Retrieval time: "
                f"{result['retrieval_time']:.2f} seconds"
            )

            print("=" * 65)

        except (requests.exceptions.RequestException,
                ValueError, KeyError) as error:

            print("\nProcessing error:", error)


if __name__ == "__main__":
    main()
