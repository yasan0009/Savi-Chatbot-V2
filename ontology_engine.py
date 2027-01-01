import json
import re
import unicodedata

from pathlib import Path
from rdflib import Graph, Namespace
from rdflib.namespace import RDF, RDFS


BASE_DIR = Path(__file__).resolve().parent

ONTOLOGY_FILE = (
    BASE_DIR / "ontology" / "student_support.ttl"
)

KNOWLEDGE_FILE = (
    BASE_DIR / "knowledge_base" / "resources.json"
)

SAVI = Namespace("https://savi.example/ontology#")


def normalize_text(text):

    return unicodedata.normalize(
        "NFKC",
        text
    ).casefold().strip()


def alias_matches(question, alias):

    question = normalize_text(question)

    alias = normalize_text(alias)

    if alias.isascii():

        pattern = (
            r"(?<!\w)"
            + re.escape(alias)
            + r"(?!\w)"
        )

        return re.search(pattern, question) is not None

    return alias in question


class OntologyEngine:

    def __init__(self):

        self.graph = Graph()

        self.graph.parse(
            ONTOLOGY_FILE,
            format="turtle"
        )

        with open(
            KNOWLEDGE_FILE,
            encoding="utf-8"
        ) as file:

            resources = json.load(file)

        known_ids = {
            resource["id"]
            for resource in resources
        }

        graph_ids = {
            str(resource_id)
            for resource_id in self.graph.objects(
                None,
                SAVI.resourceId
            )
        }

        if graph_ids != known_ids:

            raise ValueError(
                "Ontology resource IDs do not match "
                "the knowledge base."
            )


    def statistics(self):

        return {
            "triples": len(self.graph),

            "concerns": len(
                set(
                    self.graph.subjects(
                        SAVI.alias,
                        None
                    )
                )
            ),

            "resources": len(
                set(
                    self.graph.subjects(
                        RDF.type,
                        SAVI.SupportResource
                    )
                )
            ),

            "referrals": len(
                set(
                    self.graph.subjects(
                        RDF.type,
                        SAVI.ReferralService
                    )
                )
            )
        }


    def identify_concerns(self, question):

        results = []

        concepts = set(
            self.graph.subjects(
                SAVI.alias,
                None
            )
        )

        for concept in concepts:

            matched_aliases = []

            for alias in self.graph.objects(
                concept,
                SAVI.alias
            ):

                if alias_matches(question, str(alias)):

                    matched_aliases.append(str(alias))

            if not matched_aliases:
                continue

            resource_ids = []

            for resource in self.graph.objects(
                concept,
                SAVI.supportedBy
            ):

                resource_id = self.graph.value(
                    resource,
                    SAVI.resourceId
                )

                if resource_id is not None:
                    resource_ids.append(str(resource_id))

            referrals = []

            for referral in self.graph.objects(
                concept,
                SAVI.requiresReferral
            ):

                label = self.graph.value(
                    referral,
                    RDFS.label
                )

                if label is not None:
                    referrals.append(str(label))

            concept_label = self.graph.value(
                concept,
                RDFS.label
            )

            results.append({

                "concern": str(concept_label),

                "matched_aliases": sorted(
                    matched_aliases
                ),

                "resource_ids": sorted(
                    set(resource_ids)
                ),

                "referrals": sorted(
                    set(referrals)
                )

            })

        results.sort(
            key=lambda item: item["concern"]
        )

        return results


def main():

    engine = OntologyEngine()

    print("=" * 65)
    print("          SAVI - RDF ONTOLOGY ENGINE")
    print("=" * 65)

    stats = engine.statistics()

    print("RDF triples:", stats["triples"])
    print("Student concerns:", stats["concerns"])
    print("Knowledge resources:", stats["resources"])
    print("Referral services:", stats["referrals"])

    print("\nOntology validation successful!")
    print("Type 'exit' to close.")

    while True:

        question = input("\nStudent query: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        matches = engine.identify_concerns(question)

        if not matches:

            print("\nNo ontology concerns matched.")

        else:

            for match in matches:

                print("\nIdentified concern:",
                      match["concern"])

                print("Matched aliases:",
                      ", ".join(
                          match["matched_aliases"]
                      ))

                print("Related knowledge resources:",
                      ", ".join(
                          match["resource_ids"]
                      ))

                print("Recommended referral:",
                      ", ".join(
                          match["referrals"]
                      ))

                print("-" * 50)


if __name__ == "__main__":
    main()
