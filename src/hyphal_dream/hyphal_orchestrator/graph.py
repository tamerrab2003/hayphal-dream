"""
HyphalGraph: Bio-inspired fixed-size graph with conductance scoring.
Inspired by Physarum polycephalum (slime mold) network optimization.
"""
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import heapq


@dataclass
class HyphalNode:
    """A node in the HyphalGraph."""
    id: str
    embedding: np.ndarray
    conductance: float = 1.0  # 0.0-1.0, higher = better path
    activation: float = 0.0
    last_accessed: float = 0.0
    access_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HyphalEdge:
    """An edge in the HyphalGraph."""
    source: str
    target: str
    weight: float = 1.0
    conductance: float = 1.0
    usage_count: int = 0


class HyphalGraph:
    """
    Bio-inspired memory graph with Physarum-like conductance adaptation.

    Key properties:
    - Fixed size (eviction when full)
    - Conductance increases with usage (reinforcement learning)
    - Conductance decays over time (forgetting)
    - Shortest path routing via conductance-weighted Dijkstra
    """

    def __init__(self, max_nodes: int = 10000, decay_rate: float = 0.001,
                 reinforcement: float = 0.1, dim: int = 768):
        self.max_nodes = max_nodes
        self.decay_rate = decay_rate
        self.reinforcement = reinforcement
        self.dim = dim

        self.nodes: Dict[str, HyphalNode] = {}
        self.edges: Dict[Tuple[str, str], HyphalEdge] = {}
        self.adjacency: Dict[str, List[str]] = defaultdict(list)
        self.time_step = 0

    def add_node(self, node_id: str, embedding: np.ndarray,
                 metadata: Optional[Dict] = None) -> HyphalNode:
        """
        Add a node to the graph. Evict lowest-conductance node if at capacity.
        """
        # Eviction if full
        if len(self.nodes) >= self.max_nodes:
            self._evict_weakest()

        node = HyphalNode(
            id=node_id,
            embedding=embedding,
            metadata=metadata or {},
        )
        self.nodes[node_id] = node
        return node

    def add_edge(self, source: str, target: str, weight: float = 1.0):
        """Add a directed edge between two nodes."""
        if source not in self.nodes or target not in self.nodes:
            return

        key = (source, target)
        if key not in self.edges:
            self.edges[key] = HyphalEdge(source, target, weight)
            self.adjacency[source].append(target)
        else:
            self.edges[key].weight = min(self.edges[key].weight + 0.1, 2.0)

    def activate(self, node_id: str):
        """
        Activate a node (simulate signal passing through).
        Increases conductance and updates access stats.
        """
        if node_id not in self.nodes:
            return

        node = self.nodes[node_id]
        node.activation = min(node.activation + 0.5, 1.0)
        node.conductance = min(node.conductance + self.reinforcement, 1.0)
        node.access_count += 1
        node.last_accessed = self.time_step

        # Reinforce connected edges
        for target in self.adjacency[node_id]:
            key = (node_id, target)
            if key in self.edges:
                self.edges[key].conductance = min(
                    self.edges[key].conductance + self.reinforcement * 0.5, 1.0
                )
                self.edges[key].usage_count += 1

    def find_path(self, start: str, end: str, k: int = 3) -> List[List[str]]:
        """
        Find top-k paths between start and end using conductance-weighted search.
        Uses modified Dijkstra with conductance as edge weight.
        """
        if start not in self.nodes or end not in self.nodes:
            return []

        # Conductance-weighted Dijkstra (higher conductance = lower cost)
        def edge_cost(edge: HyphalEdge) -> float:
            return 1.0 / (edge.conductance + 0.01)

        paths = []
        # Simple BFS with priority queue for k shortest paths
        queue = [(0.0, [start])]
        visited = set()

        while queue and len(paths) < k:
            cost, path = heapq.heappop(queue)
            current = path[-1]

            if current == end:
                paths.append(path)
                continue

            if current in visited:
                continue
            visited.add(current)

            for target in self.adjacency[current]:
                if target not in path:  # Avoid cycles
                    key = (current, target)
                    if key in self.edges:
                        new_cost = cost + edge_cost(self.edges[key])
                        heapq.heappush(queue, (new_cost, path + [target]))

        return paths

    def query(self, embedding: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """
        Find k nearest nodes by embedding similarity, weighted by conductance.
        """
        scores = []
        for node_id, node in self.nodes.items():
            # Cosine similarity
            sim = np.dot(embedding, node.embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(node.embedding) + 1e-8
            )
            # Weight by conductance
            weighted_sim = sim * node.conductance
            scores.append((node_id, weighted_sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def step(self):
        """
        Advance time step. Apply decay to all conductances.
        """
        self.time_step += 1
        for node in self.nodes.values():
            node.conductance = max(node.conductance - self.decay_rate, 0.1)
            node.activation = max(node.activation - self.decay_rate * 2, 0.0)

        for edge in self.edges.values():
            edge.conductance = max(edge.conductance - self.decay_rate * 0.5, 0.1)

    def _evict_weakest(self):
        """Evict the node with lowest conductance * recency score."""
        if not self.nodes:
            return

        def score(node: HyphalNode) -> float:
            recency = 1.0 / (1.0 + (self.time_step - node.last_accessed) * 0.01)
            return node.conductance * recency

        weakest = min(self.nodes.values(), key=score)

        # Remove edges
        targets = list(self.adjacency[weakest.id])
        for target in targets:
            key = (weakest.id, target)
            if key in self.edges:
                del self.edges[key]
        del self.adjacency[weakest.id]

        # Remove incoming edges
        for source in list(self.adjacency.keys()):
            if weakest.id in self.adjacency[source]:
                self.adjacency[source].remove(weakest.id)
                key = (source, weakest.id)
                if key in self.edges:
                    del self.edges[key]

        del self.nodes[weakest.id]
        print(f"[INFO] Evicted node {weakest.id} (conductance={weakest.conductance:.3f})")

    def get_stats(self) -> Dict[str, Any]:
        """Get graph statistics."""
        if not self.nodes:
            return {"nodes": 0, "edges": 0, "avg_conductance": 0.0}

        avg_conductance = np.mean([n.conductance for n in self.nodes.values()])
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "avg_conductance": float(avg_conductance),
            "time_step": self.time_step,
        }
