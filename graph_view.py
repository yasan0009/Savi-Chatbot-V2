import json
import textwrap

import streamlit as st
import plotly.graph_objects as go

from rdflib.namespace import RDFS

from ontology_engine import SAVI, KNOWLEDGE_FILE


def shorten_label(text, width=24):

    return "<br>".join(
        textwrap.wrap(str(text), width=width)
    )


def make_positions(nodes, x):

    count = len(nodes)

    if count == 1:

        return {
            nodes[0]: (x, 0.5)
        }

    return {

        node: (
            x,
            1 - index / max(count - 1, 1)
        )

        for index, node in enumerate(nodes)

    }


def render_knowledge_graph(graph):

    st.subheader("Interactive knowledge graph")

    with open(
        KNOWLEDGE_FILE,
        encoding="utf-8"
    ) as file:

        resources = json.load(file)

    resource_titles = {

        resource["id"]: resource["title"]

        for resource in resources

    }

    concerns = sorted(

        set(
            graph.subjects(
                SAVI.alias,
                None
            )
        ),

        key=lambda node: str(
            graph.value(node, RDFS.label)
        )

    )

    concern_labels = {

        str(graph.value(node, RDFS.label)): node

        for node in concerns

    }

    selection = st.selectbox(

        "Explore student concern",

        ["All student concerns"]
        + list(concern_labels.keys()),

        key="graph_concern_selector"

    )

    if selection != "All student concerns":

        concerns = [
            concern_labels[selection]
        ]

    resource_nodes = set()

    referral_nodes = set()

    resource_edges = []

    referral_edges = []

    for concern in concerns:

        for resource in graph.objects(
            concern,
            SAVI.supportedBy
        ):

            resource_nodes.add(resource)

            resource_edges.append(
                (concern, resource)
            )

        for referral in graph.objects(
            concern,
            SAVI.requiresReferral
        ):

            referral_nodes.add(referral)

            referral_edges.append(
                (concern, referral)
            )

    resources_sorted = sorted(
        resource_nodes,
        key=str
    )

    referrals_sorted = sorted(
        referral_nodes,
        key=str
    )

    positions = {}

    positions.update(
        make_positions(
            resources_sorted,
            -1.3
        )
    )

    positions.update(
        make_positions(
            concerns,
            0
        )
    )

    positions.update(
        make_positions(
            referrals_sorted,
            1.3
        )
    )

    figure = go.Figure()


    # Edges between nodes

    def add_edges(edges, name, color):

        x_values = []

        y_values = []

        for source, target in edges:

            x1, y1 = positions[source]

            x2, y2 = positions[target]

            x_values.extend(
                [x1, x2, None]
            )

            y_values.extend(
                [y1, y2, None]
            )

        figure.add_trace(

            go.Scatter(

                x=x_values,

                y=y_values,

                mode="lines",

                line=dict(
                    color=color,
                    width=2
                ),

                name=name,

                hoverinfo="skip"

            )

        )


    add_edges(

        resource_edges,

        "supportedBy",

        "#729DC9"

    )

    add_edges(

        referral_edges,

        "requiresReferral",

        "#C5A15B"

    )


    # Student concern nodes

    figure.add_trace(

        go.Scatter(

            x=[
                positions[node][0]
                for node in concerns
            ],

            y=[
                positions[node][1]
                for node in concerns
            ],

            mode="markers+text",

            text=[

                shorten_label(
                    graph.value(node, RDFS.label)
                )

                for node in concerns

            ],

            textposition="top center",

            textfont=dict(
                size=12,
                color="#173A32"
            ),

            marker=dict(

                size=22,

                color="#237A60",

                line=dict(
                    width=2,
                    color="#FFFFFF"
                )

            ),

            hovertext=[

                str(
                    graph.value(node, RDFS.label)
                )

                + "<br>Aliases: "

                + ", ".join(

                    sorted(
                        str(alias)
                        for alias in graph.objects(
                            node,
                            SAVI.alias
                        )
                    )

                )

                for node in concerns

            ],

            hoverinfo="text",

            name="Student concerns"

        )

    )


    # Knowledge resource nodes

    resource_ids = [

        str(
            graph.value(node, SAVI.resourceId)
        )

        for node in resources_sorted

    ]

    figure.add_trace(

        go.Scatter(

            x=[
                positions[node][0]
                for node in resources_sorted
            ],

            y=[
                positions[node][1]
                for node in resources_sorted
            ],

            mode="markers+text",

            text=resource_ids,

            textposition="top center",

            marker=dict(

                size=19,

                color="#4786C8",

                symbol="square"

            ),

            hovertext=[

                resource_id

                + " — "

                + resource_titles.get(
                    resource_id,
                    resource_id
                )

                for resource_id in resource_ids

            ],

            hoverinfo="text",

            name="Knowledge resources"

        )

    )


    # Referral service nodes

    figure.add_trace(

        go.Scatter(

            x=[
                positions[node][0]
                for node in referrals_sorted
            ],

            y=[
                positions[node][1]
                for node in referrals_sorted
            ],

            mode="markers+text",

            text=[

                shorten_label(
                    graph.value(node, RDFS.label)
                )

                for node in referrals_sorted

            ],

            textposition="top center",

            marker=dict(

                size=19,

                color="#C59735",

                symbol="diamond"

            ),

            hovertext=[

                str(
                    graph.value(node, RDFS.label)
                )

                for node in referrals_sorted

            ],

            hoverinfo="text",

            name="Referral services"

        )

    )


    # Graph presentation

    figure.update_layout(

        template="plotly_white",

        height=780 if len(concerns) > 4 else 440,

        paper_bgcolor="#F0F6F3",

        plot_bgcolor="#F0F6F3",

        margin=dict(
            l=20,
            r=20,
            t=45,
            b=25
        ),

        xaxis=dict(

            visible=False,

            range=[-1.9, 1.9]

        ),

        yaxis=dict(

            visible=False,

            range=[-0.08, 1.15]

        ),

        legend=dict(

            orientation="h",

            x=0.5,

            xanchor="center",

            y=-0.10

        ),

        hovermode="closest",

        dragmode="pan"

    )

    st.plotly_chart(

        figure,

        use_container_width=True,

        config={

            "displaylogo": False,

            "scrollZoom": True

        }

    )

    st.caption(

        "Blue nodes represent knowledge resources. "

        "Green nodes represent student concerns. "

        "Gold nodes represent referral services. "

        "Connections originate from the concern nodes."

    )

    a, b, c = st.columns(3)

    a.metric(
        "Visible concerns",
        len(concerns)
    )

    b.metric(
        "Connected resources",
        len(resources_sorted)
    )

    c.metric(
        "Connected referrals",
        len(referrals_sorted)
    )
