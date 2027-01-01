import json
import streamlit as st

from savi_engine import SaviEngine
from graph_view import render_knowledge_graph
from ontology_engine import (
    SAVI,
    ONTOLOGY_FILE,
    KNOWLEDGE_FILE
)

from rdflib.namespace import RDFS


# Page configuration

st.set_page_config(
    page_title="Savi | Student Support",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom interface styling

st.markdown("""
<style>

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.savi-hero {
    background: linear-gradient(
        120deg,
        #123D32,
        #287D63
    );
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 24px;
}

.savi-hero h1 {
    font-size: 44px;
    color: white;
    margin: 0;
}

.savi-hero h3 {
    color: #D5EBE2;
    font-weight: 400;
}

.savi-hero p {
    color: #E0F0EA;
}

[data-testid="stMetric"] {
    background: #F0F6F3;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #DBE9E2;
}

.stButton > button {
    border-radius: 12px;
    min-height: 48px;
}

[data-testid="stChatMessage"] {
    border: 1px solid #E1EBE5;
    border-radius: 16px;
    padding: 12px;
    margin-bottom: 12px;
}

[data-testid="stText"] {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

</style>
""", unsafe_allow_html=True)


# Initialize backend

@st.cache_resource
def initialize_engine():

    return SaviEngine()


try:

    engine = initialize_engine()

except Exception:

    st.error(
        "Unable to initialize Savi. "
        "Check the ontology and vector-store files."
    )

    st.stop()


stats = engine.retriever.ontology.statistics()


# Session state

if "messages" not in st.session_state:

    st.session_state.messages = []


def clear_conversation():

    st.session_state.messages = []

    st.session_state.pop(
        "queued_question",
        None
    )


def select_question(question):

    st.session_state.queued_question = question


# Sidebar

with st.sidebar:

    st.title("🎓 Savi")

    st.caption("Student Support Assistant")

    st.divider()

    st.subheader("System information")

    st.write("**Chat model:** Gemma 3:4b")

    st.write("**Embedding model:** Nomic Embed Text")

    st.write(
        "**Retrieval:** "
        + engine.retriever.backend
    )

    st.write("**Knowledge graph:** RDF/OWL")

    st.metric(
        "Knowledge resources",
        stats["resources"]
    )

    st.metric(
        "RDF triples",
        stats["triples"]
    )

    st.divider()

    show_trace = st.toggle(
        "Show ontology and evidence trace",
        value=True
    )

    st.button(
        "Clear conversation",
        on_click=clear_conversation,
        use_container_width=True
    )

    st.divider()

    st.info(
        "Educational prototype only. "
        "Do not enter personal information, "
        "student IDs or private records."
    )

    st.caption(
        "Not a professional counselling "
        "or emergency service."
    )


# Application header

st.markdown(
    '<div class="savi-hero">'
    '<h1>Savi</h1>'
    '<h3>Your university journey, supported.</h3>'
    '<p>Multilingual and ontology-enhanced student-support assistance for Sri Lankan undergraduates.</p>'
    '</div>',
    unsafe_allow_html=True
)


# System metrics

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Knowledge resources",
    stats["resources"]
)

col2.metric(
    "RDF triples",
    stats["triples"]
)

col3.metric(
    "Student concerns",
    stats["concerns"]
)

col4.metric(
    "Referral services",
    stats["referrals"]
)


# Navigation tabs

chat_tab, knowledge_tab, ontology_tab, evaluation_tab = st.tabs([

    "💬 Student Support",

    "📚 Knowledge Base",

    "🕸️ Ontology Explorer",

    "📊 Session Analytics"

])


# Display assistant response

def display_assistant(result):

    status = result["status"]

    if status == "GENERATED":

        st.success(
            "Response generated · Citation ID check passed"
        )

    elif status == "LOCALIZED_TEMPLATE":

        st.info(
            "Localized guidance · Citation ID check passed"
        )

    elif status == "ABSTAINED":

        st.warning(
            "Insufficient supporting evidence"
        )

    elif status == "CITATION_CHECK_FAILED":

        st.warning(
            "Citation validation failed. "
            "The generated answer was withheld."
        )

    elif status == "CRISIS_REFERRAL":

        st.warning(
            "Urgent human support recommended"
        )

    st.text(result["answer"])

    st.caption(

        f"Language: {result['language']}  |  "

        f"Response time: "
        f"{result['response_time']:.2f}s  |  "

        f"Status: {status}"

    )

    if result["referrals"]:

        st.info(

            "Suggested support service: "

            + ", ".join(result["referrals"])

        )

    if not show_trace:

        return

    if status == "CRISIS_REFERRAL":

        return

    with st.expander(
        "Retrieved evidence and ontology trace"
    ):

        st.write("**Normalized query**")

        st.text(result["normalized_query"])

        st.write(
            "**Retrieval mode:**",
            result["retrieval_mode"]
        )

        st.divider()

        st.subheader("Ontology matches")

        if result["ontology_trace"]:

            for match in result["ontology_trace"]:

                st.write(
                    "**Concern:**",
                    match["concern"]
                )

                st.write(
                    "**Matched aliases:**",
                    ", ".join(match["matched_aliases"])
                )

                st.write(
                    "**Graph resources:**",
                    ", ".join(match["resource_ids"])
                )

        else:

            st.caption("No concerns matched.")

        st.divider()

        st.subheader("Selected evidence")

        if result["sources"]:

            for source in result["sources"]:

                with st.container(border=True):

                    st.write(

                        f"**{source['id']} — "
                        f"{source['title']}**"

                    )

                    st.caption(
                        source["source"]
                    )

                    st.write(
                        f"Cosine similarity: "
                        f"{source['cosine']:.4f}"
                    )

                    st.text(source["text"])

                    st.caption(
                        "Scope: "
                        + source["scope"]
                    )

                    url = source.get("url")

                    if url and url.startswith(
                        ("https://", "http://")
                    ):

                        st.link_button(
                            "Open original source",
                            url
                        )

        else:

            st.caption("No resources selected.")

        if result["excluded_sources"]:

            st.divider()

            st.subheader(
                "Excluded baseline resources"
            )

            for source in result["excluded_sources"]:

                st.write(

                    f"{source['id']} — "
                    f"{source['title']}"

                )

        if result["citation_check"]:

            st.divider()

            st.write(
                "Citation ID validation:",
                result["citation_check"]["valid"]
            )

            st.caption(
                "ID validation does not verify "
                "all factual claims."
            )


# Chat interface

with chat_tab:

    if not st.session_state.messages:

        st.subheader("How can Savi help you today?")

        a, b = st.columns(2)

        with a:

            st.button(

                "📖 Academic and examination support",

                use_container_width=True,

                on_click=select_question,

                args=(

                    "How can I prepare for my "
                    "semester examinations?",

                )

            )

            st.button(

                "💰 Scholarships and financial support",

                use_container_width=True,

                on_click=select_question,

                args=(

                    "Am I eligible for the "
                    "Mahapola scholarship?",

                )

            )

        with b:

            st.button(

                "🏠 University accommodation",

                use_container_width=True,

                on_click=select_question,

                args=(

                    "I need university "
                    "hostel accommodation.",

                )

            )

            st.button(

                "💼 Career and internship guidance",

                use_container_width=True,

                on_click=select_question,

                args=(

                    "How can I find an internship?",

                )

            )

    # Display saved conversation

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            if message["role"] == "assistant":

                display_assistant(
                    message["result"]
                )

            else:

                st.text(message["content"])


    # Input handling

    typed_question = st.chat_input(

        "Ask in English, Sinhala, Tamil or Singlish...",

        max_chars=2000

    )

    queued_question = st.session_state.pop(
        "queued_question",
        None
    )

    question = typed_question or queued_question

    if question:

        st.session_state.messages.append({

            "role": "user",

            "content": question

        })

        with st.chat_message("user"):

            st.text(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching knowledge and generating response..."
            ):

                try:

                    result = engine.answer(question)

                    st.session_state.messages.append({

                        "role": "assistant",

                        "result": result

                    })

                    display_assistant(result)

                except Exception:

                    st.error(
                        "Unable to generate a response. "
                        "Check whether Ollama is running "
                        "and try again."
                    )

        st.rerun()


# Knowledge base explorer

with knowledge_tab:

    st.header("Student-support knowledge base")

    with open(
        KNOWLEDGE_FILE,
        encoding="utf-8"
    ) as file:

        resources = json.load(file)

    categories = sorted({

        resource["category"]

        for resource in resources

    })

    selected_category = st.selectbox(

        "Filter by category",

        ["All categories"] + categories

    )

    for resource in resources:

        if (
            selected_category != "All categories"
            and resource["category"] != selected_category
        ):

            continue

        with st.expander(

            f"{resource['id']} — "
            f"{resource['title']}"

        ):

            st.write(
                "**Category:**",
                resource["category"]
            )

            st.write(
                "**Source:**",
                resource["source"]
            )

            st.text(resource["text"])

            st.caption(
                "Scope: "
                + resource["scope"]
            )

            url = resource.get("url")

            if url and url.startswith(
                ("https://", "http://")
            ):

                st.link_button(
                    "View source",
                    url
                )


# Ontology explorer

with ontology_tab:

    st.header("RDF knowledge graph")

    graph = engine.retriever.ontology.graph

    render_knowledge_graph(graph)

    rows = []

    for concept in set(
        graph.subjects(SAVI.alias, None)
    ):

        label = graph.value(
            concept,
            RDFS.label
        )

        aliases = sorted(

            str(alias)

            for alias in graph.objects(
                concept,
                SAVI.alias
            )

        )

        resource_ids = []

        for resource in graph.objects(
            concept,
            SAVI.supportedBy
        ):

            resource_id = graph.value(
                resource,
                SAVI.resourceId
            )

            if resource_id is not None:

                resource_ids.append(
                    str(resource_id)
                )

        rows.append({

            "Student concern": str(label),

            "Related resources": ", ".join(
                sorted(resource_ids)
            ),

            "Multilingual aliases": ", ".join(
                aliases
            )

        })

    rows.sort(
        key=lambda row: row["Student concern"]
    )

    st.dataframe(
        rows,
        hide_index=True,
        use_container_width=True
    )

    with st.expander(
        "View complete RDF/OWL ontology"
    ):

        st.code(

            ONTOLOGY_FILE.read_text(
                encoding="utf-8"
            ),

            language="turtle"

        )


# Session evaluation

with evaluation_tab:

    st.header("Session performance")

    results = [

        message["result"]

        for message in st.session_state.messages

        if message["role"] == "assistant"

    ]

    if results:

        generated = sum(

            result["status"] == "GENERATED"

            for result in results

        )

        abstained = sum(

            result["status"] == "ABSTAINED"

            for result in results

        )

        citation_failed = sum(

            result["status"] ==
            "CITATION_CHECK_FAILED"

            for result in results

        )

        average_time = sum(

            result["response_time"]

            for result in results

        ) / len(results)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Generated", generated)

        c2.metric("Abstained", abstained)

        c3.metric(
            "Citation failures",
            citation_failed
        )

        c4.metric(
            "Average response",
            f"{average_time:.2f}s"
        )

        localized_count = sum(
            result["status"] == "LOCALIZED_TEMPLATE"
            for result in results
        )

        crisis_count = sum(
            result["status"] == "CRISIS_REFERRAL"
            for result in results
        )

        c5, c6 = st.columns(2)

        c5.metric("Localized responses", localized_count)
        c6.metric("Crisis referrals", crisis_count)

        performance_rows = []

        for index, result in enumerate(
            results,
            start=1
        ):

            performance_rows.append({

                "Turn": index,

                "Language": result["language"],

                "Status": result["status"],

                "Response time (s)": round(
                    result["response_time"],
                    2
                ),

                "Selected sources": len(
                    result["sources"]
                )

            })

        st.dataframe(

            performance_rows,

            hide_index=True,

            use_container_width=True

        )

        st.caption(
            "Session metrics describe observed execution. "
            "They do not measure clinical or factual accuracy."
        )

    else:

        st.info(
            "Start a conversation to collect "
            "session performance results."
        )


st.divider()

st.caption(

    "Savi V2 · NLP academic project · "

    "Ontology-enhanced multilingual retrieval "

    "and local AI generation"

)
