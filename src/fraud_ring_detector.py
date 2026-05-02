"""
Fraud Ring Detector — Graph-based network analysis.
Detects coordinated fraud groups (fraud rings) by analyzing
transaction networks between senders and receivers.

Uses NetworkX to build a transaction graph:
  - Nodes: user accounts
  - Edges: transactions between them
  - Clusters: connected components with high fraud density

No Neo4j required — runs entirely in Python.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import json
from datetime import datetime
from collections import defaultdict
from config import RAW_DATA_PATH

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    print("[WARNING] networkx not installed. Run: py -m pip install networkx")


def build_transaction_graph(df: pd.DataFrame) -> "nx.DiGraph":
    """Build a directed transaction graph from raw transaction data."""
    G = nx.DiGraph()

    for _, row in df.iterrows():
        sender   = row.get('user_id', f"U{row.name}")
        receiver = row.get('receiver_id', 'UNKNOWN')
        amount   = row.get('amount', 0)
        label    = row.get('label', 0)
        ts       = row.get('timestamp', '')

        # Add nodes
        if not G.has_node(sender):
            G.add_node(sender, tx_count=0, fraud_count=0, total_sent=0)
        if not G.has_node(receiver):
            G.add_node(receiver, tx_count=0, fraud_count=0, total_sent=0)

        # Update sender attributes
        G.nodes[sender]['tx_count']    += 1
        G.nodes[sender]['fraud_count'] += int(label)
        G.nodes[sender]['total_sent']  += amount

        # Add or update edge
        if G.has_edge(sender, receiver):
            G[sender][receiver]['weight']      += 1
            G[sender][receiver]['total_amount'] += amount
            G[sender][receiver]['fraud_count']  += int(label)
        else:
            G.add_edge(sender, receiver, weight=1,
                       total_amount=amount, fraud_count=int(label))

    return G


def detect_fraud_rings(G: "nx.DiGraph", min_ring_size: int = 3,
                        min_fraud_ratio: float = 0.3) -> list:
    """
    Find strongly connected components and flag suspicious clusters.
    A fraud ring is a group where:
      - At least min_ring_size accounts are interconnected
      - At least min_fraud_ratio of transactions are flagged as fraud
    """
    rings = []
    # Use weakly connected components for directed graph
    undirected = G.to_undirected()
    components = list(nx.connected_components(undirected))

    for component in components:
        if len(component) < min_ring_size:
            continue

        subgraph = G.subgraph(component)
        total_tx  = sum(d.get('weight', 1) for _, _, d in subgraph.edges(data=True))
        fraud_tx  = sum(d.get('fraud_count', 0) for _, _, d in subgraph.edges(data=True))

        if total_tx == 0:
            continue

        fraud_ratio = fraud_tx / total_tx

        if fraud_ratio >= min_fraud_ratio:
            total_amount = sum(d.get('total_amount', 0) for _, _, d in subgraph.edges(data=True))
            rings.append({
                "ring_id"      : f"RING_{len(rings)+1:04d}",
                "accounts"     : list(component),
                "account_count": len(component),
                "total_tx"     : total_tx,
                "fraud_tx"     : fraud_tx,
                "fraud_ratio"  : round(fraud_ratio, 4),
                "total_amount" : round(total_amount, 2),
                "risk_level"   : "CRITICAL" if fraud_ratio > 0.7 else "HIGH",
            })

    # Sort by fraud ratio descending
    rings.sort(key=lambda r: r["fraud_ratio"], reverse=True)
    return rings


def analyze_high_risk_nodes(G: "nx.DiGraph", top_n: int = 10) -> pd.DataFrame:
    """Find individual accounts with the most suspicious behavior."""
    node_data = []
    for node, attrs in G.nodes(data=True):
        tx_count    = attrs.get('tx_count', 0)
        fraud_count = attrs.get('fraud_count', 0)
        total_sent  = attrs.get('total_sent', 0)
        in_degree   = G.in_degree(node)   # How many sent money TO this node
        out_degree  = G.out_degree(node)  # How many this node sent to

        if tx_count == 0:
            continue

        fraud_ratio = fraud_count / tx_count
        node_data.append({
            "account_id"  : node,
            "tx_count"    : tx_count,
            "fraud_count" : fraud_count,
            "fraud_ratio" : round(fraud_ratio, 4),
            "total_sent"  : round(total_sent, 2),
            "in_degree"   : in_degree,
            "out_degree"  : out_degree,
            "risk_score"  : round(fraud_ratio * tx_count * (out_degree + 1), 2),
        })

    df = pd.DataFrame(node_data).sort_values("risk_score", ascending=False)
    return df.head(top_n)


def run_fraud_ring_detection():
    if not NETWORKX_AVAILABLE:
        print("[ERROR] networkx is required. Run: py -m pip install networkx")
        return

    print("=" * 60)
    print("  FRAUDSHIELD AI -- FRAUD RING DETECTOR")
    print("=" * 60)

    try:
        df = pd.read_csv(RAW_DATA_PATH)
    except FileNotFoundError:
        print(f"[ERROR] Raw data not found at {RAW_DATA_PATH}")
        print("  Run data_simulator.py first.")
        return

    print(f"\n  Building transaction graph from {len(df):,} transactions...")
    G = build_transaction_graph(df)

    print(f"  Graph: {G.number_of_nodes():,} accounts, {G.number_of_edges():,} transaction edges")

    # Detect fraud rings
    print(f"\n  Detecting fraud rings (min size=3, fraud ratio>=30%)...")
    rings = detect_fraud_rings(G, min_ring_size=3, min_fraud_ratio=0.30)

    print(f"\n  Found {len(rings)} potential fraud rings:")
    print("-" * 60)

    for ring in rings[:10]:  # Show top 10
        print(f"\n  {ring['ring_id']} [{ring['risk_level']}]")
        print(f"    Accounts      : {ring['account_count']}")
        print(f"    Total TXs     : {ring['total_tx']}")
        print(f"    Fraud TXs     : {ring['fraud_tx']} ({ring['fraud_ratio']*100:.1f}%)")
        print(f"    Total Amount  : ETB {ring['total_amount']:,.2f}")
        print(f"    Members       : {', '.join(ring['accounts'][:5])}{'...' if len(ring['accounts']) > 5 else ''}")

    # High-risk individual nodes
    print("\n" + "-" * 60)
    print("  TOP 10 HIGHEST-RISK INDIVIDUAL ACCOUNTS:")
    print("-" * 60)
    top_nodes = analyze_high_risk_nodes(G, top_n=10)
    print(top_nodes.to_string(index=False))

    # Save outputs
    os.makedirs("logs", exist_ok=True)
    rings_path = "logs/fraud_rings.json"
    nodes_path = "logs/high_risk_accounts.csv"

    with open(rings_path, "w") as f:
        json.dump(rings, f, indent=2)
    top_nodes.to_csv(nodes_path, index=False)

    print(f"\n  Fraud rings saved to  : {rings_path}")
    print(f"  High-risk accounts    : {nodes_path}")
    print("=" * 60)

    return rings, top_nodes


if __name__ == "__main__":
    run_fraud_ring_detection()
