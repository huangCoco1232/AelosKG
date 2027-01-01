#!/usr/bin/env python3
"""
Visualize a KG store (N-Quads) as a galaxy-style Knowledge Graph.

Creates a visualization similar to DailyDialog style with:
- Persons in the center
- Topics arranged in a circle around them
- Episodes clustered by topic
- Color coding by sentiment/mood
- Different shapes for different persons
"""
from __future__ import annotations

import argparse
import json
import sys
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import seaborn as sns
    sns.set_theme(style="white")
except ImportError:
    pass


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to kg_store.nq or turns.jsonl")
    ap.add_argument("--output", required=True, help="Path to output PNG")
    ap.add_argument("--max_episodes", type=int, default=800, help="Limit total episodes")
    ap.add_argument("--max_episodes_per_topic", type=int, default=60, help="Max episodes per topic")
    return ap.parse_args()


def get_episode_text(cg: "ConjunctiveGraph", ep: "URIRef") -> str | None:
    """Extract episode text if available."""
    for pred in [EX.text, EX.utterance, EX.content]:
        for o in cg.objects(ep, pred):
            return str(o)
    return None


def simple_sentiment_analysis(text: str) -> str:
    """Keyword-based sentiment analysis (from DailyDialog visualizer)."""
    if not text:
        return "NEUTRAL"
    
    text_lower = text.lower()
    pos_keywords = ['love', 'like', 'good', 'great', 'happy', 'enjoy', 'best', 'nice', 
                    'wonderful', 'beautiful', 'glad', 'thanks', 'thank', 'excellent', 
                    'pleased', 'pleasant']
    neg_keywords = ['hate', 'bad', 'sad', 'terrible', 'awful', 'pain', 'hurt', 'sorry', 
                    'afraid', 'worse', 'boring', 'lonely', 'problem', 'wrong', 'difficult',
                    'worried', 'disappointed']
    
    pos_score = sum(1 for w in pos_keywords if w in text_lower)
    neg_score = sum(1 for w in neg_keywords if w in text_lower)
    
    if pos_score > neg_score:
        return "POSITIVE"
    elif neg_score > pos_score:
        return "NEGATIVE"
    return "NEUTRAL"


def load_turns(input_path: Path) -> List[dict]:
    """Load turns from a JSONL file."""
    data: List[dict] = []
    print(f"Loading turns from {input_path}...")
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    print(f"Loaded {len(data)} turns.")
    return data


def extract_speaker_and_text(text: str) -> Tuple[str | None, str]:
    """Extract speaker label and cleaned text from a turn."""
    if text.startswith("Person A: "):
        return "Person A", text[len("Person A: "):].strip()
    if text.startswith("Person B: "):
        return "Person B", text[len("Person B: "):].strip()
    return None, text.strip()


def build_person_key(record: dict, speaker: str | None) -> str | None:
    """Build a stable person key from record metadata (cluster by person_id only)."""
    person_id = record.get("person_id")
    if person_id:
        return str(person_id)
    if speaker:
        return speaker
    return None


def build_person_label(person_id: str | None, speaker: str | None) -> str:
    if person_id:
        return str(person_id)
    if speaker:
        return speaker
    return "Unknown"


def build_graph_from_turns(
    records: List[dict],
    max_episodes: int,
    max_episodes_per_topic: int,
) -> Tuple[nx.Graph, Set[str]]:
    """Build graph from turns.jsonl records."""
    topics: Set[str] = set()
    episodes_by_topic: Dict[str, List[Tuple[int, dict]]] = defaultdict(list)

    for i, record in enumerate(records):
        topic = record.get("intended_topic") or record.get("retrieval_top_topic_iri") or "unknown"
        topics.add(topic)
        episodes_by_topic[topic].append((i, record))

    for topic in list(episodes_by_topic.keys()):
        if len(episodes_by_topic[topic]) > max_episodes_per_topic:
            episodes_by_topic[topic] = random.sample(
                episodes_by_topic[topic],
                max_episodes_per_topic,
            )

    persons: Set[str] = set()
    person_labels: Dict[str, str] = {}
    for topic, eps in episodes_by_topic.items():
        for _, record in eps:
            speaker, _ = extract_speaker_and_text(record.get("text", ""))
            person_key = build_person_key(record, speaker)
            if person_key:
                persons.add(person_key)
                person_labels[person_key] = build_person_label(record.get("person_id"), speaker)

    if not persons:
        persons.update(["Person A", "Person B"])
        person_labels["Person A"] = "Person A"
        person_labels["Person B"] = "Person B"

    G = nx.Graph()

    for p in sorted(persons):
        G.add_node(p, type="person", label=person_labels.get(p, p))

    topic_node_map: Dict[str, str] = {}
    for t in topics:
        topic_node_id = f"topic:{t}"
        topic_node_map[t] = topic_node_id
        G.add_node(topic_node_id, type="topic", label=extract_label(str(t)))
        for p in persons:
            G.add_edge(p, topic_node_id, type="person-topic")

    episode_count = 0
    for topic, eps in episodes_by_topic.items():
        for i, record in eps:
            if episode_count >= max_episodes:
                break
            speaker, cleaned_text = extract_speaker_and_text(record.get("text", ""))
            sentiment = simple_sentiment_analysis(cleaned_text)
            ep_id = record.get("turn_id") or f"turn-{i}"
            topic_node_id = topic_node_map.get(topic, f"topic:{topic}")
            person_key = build_person_key(record, speaker)
            G.add_node(
                ep_id,
                type="episode",
                topic=topic_node_id,
                person=person_key,
                sentiment=sentiment,
                text=cleaned_text,
            )
            G.add_edge(topic_node_id, ep_id, type="topic-episode")
            episode_count += 1

    return G, topics


def get_episode_sentiment(cg: "ConjunctiveGraph", ep: "URIRef") -> str:
    """Determine sentiment from text, mood, or trend qualifiers."""
    text = get_episode_text(cg, ep)
    if text:
        text_sentiment = simple_sentiment_analysis(text)
        if text_sentiment != "NEUTRAL":
            return text_sentiment
    
    mood = None
    trend = None
    
    for o in cg.objects(ep, EX.mood):
        try:
            mood = int(o)
        except:
            pass
    
    for o in cg.objects(ep, EX.trend):
        try:
            trend = int(o)
        except:
            pass
    
    if mood and mood > 0:
        return "POSITIVE"
    if trend and trend > 0:
        return "POSITIVE"
    
    if mood and mood < 0:
        return "NEGATIVE"
    if trend and trend < 0:
        return "NEGATIVE"
    
    return "NEUTRAL"


def extract_label(iri: str) -> str:
    """Extract readable label from IRI."""
    if ":" in iri:
        label = iri.split(":")[-1]
    elif "/" in iri:
        label = iri.split("/")[-1]
    else:
        label = iri
    return label.replace("_", " ").replace("-", " ").title()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise FileNotFoundError(f"KG store not found: {in_path}")

    if in_path.suffix == ".jsonl":
        records = load_turns(in_path)
        G, topics = build_graph_from_turns(
            records,
            max_episodes=args.max_episodes,
            max_episodes_per_topic=args.max_episodes_per_topic,
        )
    else:
        from rdflib import ConjunctiveGraph, URIRef
        from src.kg_store.backends.rdflib_store import EX
        globals()["EX"] = EX

        print(f"Loading KG from {in_path}...")
        cg = ConjunctiveGraph()
        cg.parse(str(in_path), format="nquads")

        # Extract structure
        persons: Set[URIRef] = set()
        episodes: Set[URIRef] = set()
        topics: Set[URIRef] = set()
        
        ep_to_person: Dict[URIRef, URIRef] = {}
        ep_to_topic: Dict[URIRef, URIRef] = {}
        episodes_by_topic: Dict[URIRef, List[URIRef]] = defaultdict(list)

        for s, p, o in cg.triples((None, EX.hasEpisode, None)):
            persons.add(s)
            episodes.add(o)
            ep_to_person[o] = s

        for s, p, o in cg.triples((None, EX.aboutTopic, None)):
            episodes.add(s)
            topics.add(o)
            ep_to_topic[s] = o
            episodes_by_topic[o].append(s)

        print(f"Found {len(persons)} persons, {len(episodes)} episodes, {len(topics)} topics")

        # Limit episodes per topic for readability
        for topic in episodes_by_topic:
            if len(episodes_by_topic[topic]) > args.max_episodes_per_topic:
                episodes_by_topic[topic] = random.sample(
                    episodes_by_topic[topic], 
                    args.max_episodes_per_topic
                )

        # Build graph
        G = nx.Graph()
        
        persons_list = sorted(list(persons))
        for p in persons_list:
            G.add_node(str(p), type="person", iri=p)
        
        for t in topics:
            G.add_node(str(t), type="topic", iri=t, label=extract_label(str(t)))
            for p in persons_list:
                G.add_edge(str(p), str(t), type="person-topic")
        
        episode_count = 0
        for topic, eps in episodes_by_topic.items():
            for ep in eps:
                if episode_count >= args.max_episodes:
                    break
                person = ep_to_person.get(ep)
                sentiment = get_episode_sentiment(cg, ep)
                text = get_episode_text(cg, ep)
                
                G.add_node(
                    str(ep), 
                    type="episode", 
                    iri=ep,
                    topic=str(topic),
                    person=str(person) if person else None,
                    sentiment=sentiment,
                    text=text or ""
                )
                G.add_edge(str(topic), str(ep), type="topic-episode")
                episode_count += 1

    print(f"Building layout for {G.number_of_nodes()} nodes...")


    pos = {}
    
    # 1. Position persons in center
    person_list = [n for n in G.nodes() if G.nodes[n]["type"] == "person"]
    if len(person_list) == 1:
        pos[person_list[0]] = np.array([0, 0])
    elif len(person_list) == 2:
        pos[person_list[0]] = np.array([-6, 0])
        pos[person_list[1]] = np.array([6, 0])
    else:
        radius_person = 10.0
        for i, p in enumerate(person_list):
            angle = 2 * math.pi * i / len(person_list)
            pos[p] = np.array([radius_person * math.cos(angle), radius_person * math.sin(angle)])
    
    # 2. Position topics in a circle
    topic_list = [n for n in G.nodes() if G.nodes[n]["type"] == "topic"]
    radius_topic = 50.0
    topic_centers = {}
    
    for i, topic in enumerate(topic_list):
        angle = 2 * math.pi * i / len(topic_list)
        x = radius_topic * math.cos(angle)
        y = radius_topic * math.sin(angle)
        center = np.array([x, y])
        topic_centers[topic] = center
        pos[topic] = center
    
    # 3. Position episodes around their topic centers
    for node in G.nodes():
        if G.nodes[node]["type"] == "episode":
            topic = G.nodes[node]["topic"]
            if topic in topic_centers:
                center = topic_centers[topic]
                # Random scatter around topic
                scatter = np.random.normal(0, 3.5, 2)
                pos[node] = center + scatter

    print("Rendering visualization...")
    plt.figure(figsize=(30, 30))
    
    # 1. Draw edges
    person_topic_edges = [(u, v) for (u, v, d) in G.edges(data=True) if d.get("type") == "person-topic"]
    nx.draw_networkx_edges(G, pos, edgelist=person_topic_edges, width=2.0, alpha=0.3, edge_color="#7F8C8D")
    
    topic_ep_edges = [(u, v) for (u, v, d) in G.edges(data=True) if d.get("type") == "topic-episode"]
    nx.draw_networkx_edges(G, pos, edgelist=topic_ep_edges, width=0.8, alpha=0.3, edge_color="#BDC3C7")
    
    # 2. Draw episode nodes by person and sentiment
    episode_nodes = [n for n in G.nodes() if G.nodes[n]["type"] == "episode"]
    
    # Group episodes by person for shape assignment
    persons_map = {p: i for i, p in enumerate(person_list)}
    
    def get_props(nodes):
        colors = [G.nodes[n].get("sentiment_color", "#BDC3C7") for n in nodes]
        sizes = [200] * len(nodes)
        return colors, sizes
    
    for person_idx, person in enumerate(person_list):
        person_episodes = [n for n in episode_nodes if G.nodes[n].get("person") == person]
        if not person_episodes:
            continue
        
        for n in person_episodes:
            sentiment = G.nodes[n].get("sentiment", "NEUTRAL")
            if sentiment == "POSITIVE":
                G.nodes[n]["sentiment_color"] = "#2ECC71"  # Green
            elif sentiment == "NEGATIVE":
                G.nodes[n]["sentiment_color"] = "#E74C3C"  # Red
            else:
                G.nodes[n]["sentiment_color"] = "#BDC3C7"  # Grey
        
        # Shape by person (circle, square, diamond)
        shape = 'o' if person_idx == 0 else 's' if person_idx == 1 else 'd'
        
        colors, sizes = get_props(person_episodes)
        nx.draw_networkx_nodes(
            G, pos, 
            nodelist=person_episodes,
            node_color=colors,
            node_size=sizes,
            node_shape=shape,
            linewidths=1.5,
            edgecolors='#555555',
            alpha=0.8
        )
    
    topic_nodes = [n for n in G.nodes() if G.nodes[n]["type"] == "topic"]
    nx.draw_networkx_nodes(
        G, pos,
        nodelist=topic_nodes,
        node_color="#95A5A6",
        node_size=800,
        alpha=0.8,
        linewidths=2,
        edgecolors='#2C3E50'
    )
    
    person_colors = ["#2C3E50", "#8E44AD", "#16A085", "#D35400"]
    for i, person in enumerate(person_list):
        nx.draw_networkx_nodes(
            G, pos,
            nodelist=[person],
            node_color=person_colors[i % len(person_colors)],
            node_size=6500,
            linewidths=3,
            edgecolors='white'
        )
    
    person_labels = {p: G.nodes[p].get("label", extract_label(p)) for p in person_list}
    nx.draw_networkx_labels(
        G, pos,
        labels=person_labels,
        font_color="white",
        font_weight="bold",
        font_size=16
    )
    
    for topic in topic_nodes:
        label = G.nodes[topic].get("label", extract_label(topic))
        x, y = pos[topic]
        dist = np.linalg.norm(np.array([x, y]))
        if dist > 0:
            offset = np.array([x, y]) / dist * 2.5
            label_pos = np.array([x, y]) + offset
        else:
            label_pos = np.array([x, y])
        
        plt.text(
            label_pos[0], label_pos[1], label,
            fontsize=14, fontweight='bold',
            ha='center', va='center',
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
            zorder=10
        )
    
    print("Annotating sample episodes...")
    annotated_nodes = []
    topics_list = list(set(G.nodes[n].get("topic") for n in episode_nodes if G.nodes[n].get("topic")))
    
    for topic in topics_list:
        topic_episodes = [n for n in episode_nodes if G.nodes[n].get("topic") == topic and G.nodes[n].get("text")]
        if topic_episodes:
            # Pick 2 samples per topic
            samples = random.sample(topic_episodes, min(2, len(topic_episodes)))
            annotated_nodes.extend(samples)
    
    for node in annotated_nodes:
        x, y = pos[node]
        text = G.nodes[node].get("text", "")
        # Truncate text
        if len(text) > 25:
            text = text[:22] + "..."
        
        if text:
            plt.text(
                x, y, text,
                fontsize=8, fontweight='normal',
                ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFE0", ec="black", alpha=0.8),
                zorder=20
            )
    
    legend_elements = [
        mpatches.Patch(color='#95A5A6', label='Topic'),
        mpatches.Patch(color='#2ECC71', label='Positive Episode'),
        mpatches.Patch(color='#E74C3C', label='Negative Episode'),
        mpatches.Patch(color='#BDC3C7', label='Neutral Episode'),
    ]
    
    person_colors = ["#2C3E50", "#8E44AD", "#16A085", "#D35400"]
    for i, person in enumerate(person_list[:4]):
        legend_elements.append(
            mpatches.Patch(color=person_colors[i], label=person_labels.get(person, extract_label(person)))
        )
    
    if len(person_list) > 1:
        legend_elements.extend([
            plt.Line2D([0], [0], marker='o', color='w', 
                      label=f'{person_labels.get(person_list[0], extract_label(person_list[0]))} (Circle)',
                      markerfacecolor='gray', markersize=10),
        ])
        if len(person_list) > 1:
            legend_elements.append(
                plt.Line2D([0], [0], marker='s', color='w',
                          label=f'{person_labels.get(person_list[1], extract_label(person_list[1]))} (Square)',
                          markerfacecolor='gray', markersize=10)
            )
    
    plt.legend(handles=legend_elements, loc='upper left', fontsize=14)
    
    total_eps = len([n for n in G.nodes() if G.nodes[n]["type"] == "episode"])
    plt.title(
        f"Knowledge Graph\n({total_eps} Episodes, {len(topics)} Topics)",
        fontsize=24,
        fontweight='bold'
    )
    plt.axis('off')
    
    plt.savefig(out_path, bbox_inches='tight', dpi=150)
    print(f"Visualization saved to {out_path}")


if __name__ == "__main__":
    main()
