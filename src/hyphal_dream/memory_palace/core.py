"""
Memory Palace: Multi-modal fragment storage and retrieval.
FIXED: Search now handles query embedding generation and dimension mismatch.
"""
import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
import json
import pickle

from ..types import Fragment

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("[WARN] FAISS not available. Install: pip install faiss-cpu or faiss-gpu")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


class MemoryPalace:
    """
    Multi-modal memory storage with dense (embedding) and sparse (keyword) retrieval.

    FIXES:
    1. Query embedding auto-generation when not provided
    2. Dimension validation and auto-resize
    3. Fallback to brute force when FAISS unavailable
    4. Proper index rebuild after load
    """

    def __init__(self, dim: int = 768, index_path: Optional[str] = None,
                 embedding_model: str = "all-MiniLM-L6-v2"):
        self.dim = dim
        self.index_path = index_path
        self.fragments: Dict[str, Fragment] = {}
        self.keyword_index: Dict[str, List[str]] = {}  # keyword -> fragment_ids

        # Embedding model for text queries
        self.embedder = None
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.embedder = SentenceTransformer(embedding_model)
                # Verify dimension matches
                test_emb = self.embedder.encode("test")
                if test_emb.shape[0] != dim:
                    print(f"[WARN] Embedder dim ({test_emb.shape[0]}) != configured dim ({dim}). "
                          f"Using embedder dim.")
                    self.dim = test_emb.shape[0]
            except Exception as e:
                print(f"[WARN] Could not load embedder: {e}")

        # FAISS index
        if FAISS_AVAILABLE:
            self.index = faiss.IndexFlatIP(self.dim)  # Inner product = cosine for normalized vectors
            self.faiss_ids: Dict[int, str] = {}  # faiss_idx -> fragment_id
        else:
            self.index = None
            self.faiss_ids = {}

        # Load existing if path provided
        if index_path and Path(index_path).exists():
            self.load(index_path)

    def _get_query_embedding(self, query: str) -> np.ndarray:
        """
        FIXED: Generate query embedding with dimension validation.
        """
        if self.embedder is not None:
            try:
                emb = self.embedder.encode(query, convert_to_numpy=True)
                # Ensure float32 and correct shape
                emb = emb.astype(np.float32)

                # Handle dimension mismatch
                if emb.shape[0] != self.dim:
                    print(f"[WARN] Query embedding dim ({emb.shape[0]}) != index dim ({self.dim}). "
                          f"Resizing...")
                    if emb.shape[0] > self.dim:
                        emb = emb[:self.dim]
                    else:
                        emb = np.pad(emb, (0, self.dim - emb.shape[0]), mode='constant')

                return emb
            except Exception as e:
                print(f"[WARN] Embedder failed: {e}. Using random embedding.")

        # Fallback: random embedding (for testing without sentence-transformers)
        print(f"[WARN] No embedder available. Using random query embedding.")
        return np.random.randn(self.dim).astype(np.float32)

    def add(self, fragment: Fragment) -> bool:
        """
        Add a fragment to the Memory Palace.
        FIXED: Validates embedding dimension before adding.
        """
        # Validate embedding dimension
        if fragment.embedding.shape[0] != self.dim:
            print(f"[WARN] Fragment {fragment.id} embedding dim ({fragment.embedding.shape[0]}) "
                  f"!= index dim ({self.dim}). Resizing...")
            if fragment.embedding.shape[0] > self.dim:
                fragment.embedding = fragment.embedding[:self.dim]
            else:
                fragment.embedding = np.pad(
                    fragment.embedding, 
                    (0, self.dim - fragment.embedding.shape[0]), 
                    mode='constant'
                )

        self.fragments[fragment.id] = fragment

        # Add to FAISS
        if self.index is not None:
            vec = fragment.embedding.reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(vec)
            idx = len(self.faiss_ids)
            self.faiss_ids[idx] = fragment.id
            self.index.add_with_ids(vec, np.array([idx], dtype=np.int64))

        # Add to keyword index
        for tag in fragment.tags:
            if tag not in self.keyword_index:
                self.keyword_index[tag] = []
            self.keyword_index[tag].append(fragment.id)

        return True

    def search(self, query: str, query_embedding: Optional[np.ndarray] = None,
               k: int = 10, alpha: float = 0.7) -> List[Tuple[Fragment, float]]:
        """
        FIXED: Hybrid search with proper embedding generation and dimension handling.

        Args:
            query: Text query
            query_embedding: Optional pre-computed embedding
            k: Number of results
            alpha: Weight for dense vs sparse (0.7 = 70% dense, 30% sparse)

        Returns:
            List of (Fragment, score) tuples, sorted by score
        """
        if len(self.fragments) == 0:
            print(f"[SEARCH] Memory Palace is empty. No results.")
            return []

        results = []

        # Generate or validate query embedding
        if query_embedding is None:
            query_embedding = self._get_query_embedding(query)
        else:
            # Validate provided embedding
            query_embedding = query_embedding.astype(np.float32)
            if query_embedding.shape[0] != self.dim:
                print(f"[WARN] Provided embedding dim ({query_embedding.shape[0]}) != index dim ({self.dim}). Resizing.")
                if query_embedding.shape[0] > self.dim:
                    query_embedding = query_embedding[:self.dim]
                else:
                    query_embedding = np.pad(
                        query_embedding, 
                        (0, self.dim - query_embedding.shape[0]), 
                        mode='constant'
                    )

        # Dense retrieval
        dense_scores: Dict[str, float] = {}
        if self.index is not None and len(self.faiss_ids) > 0:
            vec = query_embedding.reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(vec)

            # Search FAISS
            search_k = min(k * 2, len(self.faiss_ids))
            D, I = self.index.search(vec, search_k)

            for score, idx in zip(D[0], I[0]):
                if idx >= 0 and idx in self.faiss_ids:
                    frag_id = self.faiss_ids[idx]
                    dense_scores[frag_id] = float(score)
        else:
            # Brute force fallback
            print(f"[SEARCH] FAISS not available, using brute force search...")
            for frag_id, fragment in self.fragments.items():
                # Cosine similarity
                emb_norm = fragment.embedding / (np.linalg.norm(fragment.embedding) + 1e-8)
                query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
                sim = float(np.dot(emb_norm, query_norm))
                dense_scores[frag_id] = sim

        # Sparse retrieval
        sparse_scores: Dict[str, float] = {}
        query_words = query.lower().split()
        for word in query_words:
            if word in self.keyword_index:
                for frag_id in self.keyword_index[word]:
                    sparse_scores[frag_id] = sparse_scores.get(frag_id, 0) + 1.0

        # Normalize sparse scores
        max_sparse = max(sparse_scores.values()) if sparse_scores else 1.0
        for fid in sparse_scores:
            sparse_scores[fid] /= max_sparse

        # Combine scores
        all_ids = set(dense_scores.keys()) | set(sparse_scores.keys())
        combined = {}
        for fid in all_ids:
            d = dense_scores.get(fid, 0.0)
            s = sparse_scores.get(fid, 0.0)
            combined[fid] = alpha * d + (1 - alpha) * s

        # Sort and return top-k
        sorted_ids = sorted(combined.keys(), key=lambda x: combined[x], reverse=True)[:k]
        for fid in sorted_ids:
            if fid in self.fragments:
                results.append((self.fragments[fid], combined[fid]))

        print(f"[SEARCH] Query: '{query[:50]}...' -> {len(results)} results "
              f"(dense: {len(dense_scores)}, sparse: {len(sparse_scores)})")
        return results

    def save(self, path: str):
        """Save Memory Palace to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "fragments": {fid: {
                "id": f.id,
                "embedding": f.embedding.tobytes(),
                "embedding_shape": f.embedding.shape,
                "metadata": f.metadata,
                "source_path": f.source_path,
                "frame_range": f.frame_range,
                "tags": f.tags,
            } for fid, f in self.fragments.items()},
            "keyword_index": self.keyword_index,
            "dim": self.dim,
            "faiss_ids": self.faiss_ids,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"[OK] Saved Memory Palace to {path} ({len(self.fragments)} fragments, dim={self.dim})")

    def load(self, path: str):
        """Load Memory Palace from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        self.dim = data.get("dim", self.dim)
        self.keyword_index = data.get("keyword_index", {})
        self.faiss_ids = data.get("faiss_ids", {})

        # Reconstruct fragments
        self.fragments = {}
        embeddings = []
        for fid, fdata in data["fragments"].items():
            emb = np.frombuffer(fdata["embedding"], dtype=np.float32)
            emb = emb.reshape(fdata["embedding_shape"])

            # Handle dimension mismatch on load
            if emb.shape[0] != self.dim:
                print(f"[WARN] Loaded fragment {fid} dim ({emb.shape[0]}) != current dim ({self.dim}). Resizing.")
                if emb.shape[0] > self.dim:
                    emb = emb[:self.dim]
                else:
                    emb = np.pad(emb, (0, self.dim - emb.shape[0]), mode='constant')

            frag = Fragment(
                id=fdata["id"],
                embedding=emb,
                metadata=fdata["metadata"],
                source_path=fdata["source_path"],
                frame_range=fdata["frame_range"],
                tags=fdata["tags"],
            )
            self.fragments[fid] = frag
            embeddings.append(emb)

        # Rebuild FAISS index
        if FAISS_AVAILABLE and embeddings:
            self.index = faiss.IndexFlatIP(self.dim)
            # Use add_with_ids to maintain mapping
            self.faiss_ids = {}
            for i, emb in enumerate(embeddings):
                vec = emb.reshape(1, -1).astype(np.float32)
                faiss.normalize_L2(vec)
                self.faiss_ids[i] = list(self.fragments.keys())[i]
                if hasattr(self.index, 'add_with_ids'):
                    self.index.add_with_ids(vec, np.array([i], dtype=np.int64))
                else:
                    self.index.add(vec)

        print(f"[OK] Loaded Memory Palace from {path} ({len(self.fragments)} fragments, dim={self.dim})")

    def __len__(self) -> int:
        return len(self.fragments)
