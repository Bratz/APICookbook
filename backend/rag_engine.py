"""
Lightweight RAG engine optimized for API documentation
Uses latest efficient embedding models and vector stores
Enhanced with auto-training and knowledge base integration
"""

import json
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import logging
from pathlib import Path
import pickle
import hashlib
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class Document:
    """Document chunk for RAG"""
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[np.ndarray] = None
    chunk_id: str = ""

class LightweightRAG:
    """
    Efficient RAG system using small models
    Implements latest techniques from 2024
    Enhanced with auto-training and caching
    """

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
    # bge cosine scores are compressed (~0.45-0.9). On the cleaned BaNCS text, the 30
    # developer questions in tests/test_retrieval.py score 0.67-0.87 at top-1 and
    # off-topic questions ("weather in paris", "zzqx nonsense") 0.46-0.58.
    # Below this, callers fall back to keyword search.
    # ponytail: tuned on 30 + 12 hand-written queries; retune with real query logs or a new model.
    MIN_SCORE = 0.62
    INDEX_VERSION = 3  # bump when document construction changes, to rebuild the cache

    # BaNCS operation names abbreviate heavily (AMBT0119UpdCashBlckIntfUsingPUT);
    # embedding models only understand the full words. Read off the catalogue's names.
    ABBREVIATIONS = {
        "acnt": "account", "acct": "account", "acnts": "accounts", "actv": "active", "blck": "block",
        "blk": "block", "bal": "balance", "blnc": "balance", "blncs": "balances", "dtls": "details",
        "lst": "list", "cust": "customer", "chq": "cheque", "rpymnt": "repayment", "pymnt": "payment",
        "stmnt": "statement", "statmnt": "statement", "clsr": "closure", "cls": "closure", "crt": "create",
        "mod": "modify", "mdfy": "modify", "upd": "update", "txn": "transaction", "txns": "transactions",
        "intrst": "interest", "inrt": "interest rate", "exrt": "exchange rate", "ibrt": "interbank rate",
        "rlsd": "released", "rls": "release", "auth": "authorise", "ftch": "fetch", "rvrsl": "reversal",
        "rvrs": "reverse", "rqst": "request", "req": "request", "cltrl": "collateral", "grnte": "guarantee",
        "prprty": "property", "dsbrsmnt": "disbursement", "disb": "disbursement", "disbur": "disbursement",
        "mtrty": "maturity", "erl": "early", "instlmt": "instalment", "adrs": "address", "comm": "communication",
        "orgntng": "originating", "rspnd": "responding", "vldt": "validate", "gen": "generate",
        "resr": "reservation", "schdl": "schedule", "sch": "schedule", "amnt": "amount", "prdt": "product",
        "prd": "product", "usr": "user", "frzng": "freezing", "unblck": "unblock", "lnk": "link",
        "cncl": "cancel", "rjct": "reject", "rej": "reject", "maint": "maintenance", "hist": "history",
        "rcvbl": "receivable", "dl": "deal", "td": "term deposit", "rd": "recurring deposit",
        "pdc": "post dated cheque", "loc": "line of credit", "bp": "customer", "ib": "internet banking",
        "npa": "non performing asset", "rng": "running", "calc": "calculate",
    }

    def __init__(self, 
                 knowledge_base=None,
                 embedding_model: str = "BAAI/bge-small-en-v1.5",
                 auto_train: bool = True):
        self.kb = knowledge_base
        self.embedding_model_name = embedding_model
        self.embedding_model = None
        self.documents: List[Document] = []
        # ponytail: plain float32 matrix (~3k x 384, a few MB). int8/Matryoshka tricks
        # removed - they saved nothing here and the int8 dot product overflowed.
        self.embeddings_matrix = None

        # Caching paths
        self.cache_dir = Path("models/rag_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_dir / "rag_index.pkl"
        self.hash_path = self.cache_dir / "kb_hash.txt"
        
        # Initialize embedding model
        self._initialize_embedding_model()
        
        # Auto-train if knowledge base provided
        if auto_train and self.kb:
            self._auto_train_if_needed()
    
    def _initialize_embedding_model(self):
        """Load the embedding model. Without sentence-transformers this raises, and the app falls back
        to keyword search (main.py), so there is no second search engine here."""
        from sentence_transformers import SentenceTransformer

        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        # FP16 only helps on GPU; on CPU it is slower and loses precision
        if self.embedding_model.device.type == "cuda":
            self.embedding_model.half()
        logger.info(f"Loaded embedding model: {self.embedding_model_name}")

    def _get_kb_hash(self) -> str:
        """Generate hash of knowledge base for cache invalidation"""
        if not self.kb or not hasattr(self.kb, 'endpoints'):
            return "empty"
        
        # Create deterministic hash of KB content + how it was embedded,
        # so switching model (or TF-IDF <-> embeddings) rebuilds the cache
        kb_summary = {
            'model': self.embedding_model_name,
            'version': self.INDEX_VERSION,
            'count': len(self.kb.endpoints),
            'endpoints': sorted([
                (name, data.get('url', ''), data.get('method', ''))
                for name, data in self.kb.endpoints.items()
            ])
        }
        
        kb_str = json.dumps(kb_summary, sort_keys=True)
        return hashlib.sha256(kb_str.encode()).hexdigest()[:16]
    
    def _needs_training(self) -> bool:
        """Check if retraining is needed"""
        if not self.index_path.exists() or not self.hash_path.exists():
            return True
        
        try:
            with open(self.hash_path, 'r') as f:
                stored_hash = f.read().strip()
            
            current_hash = self._get_kb_hash()
            needs_update = stored_hash != current_hash
            
            if needs_update:
                logger.info(f"RAG: KB changed (hash: {stored_hash[:8]}... -> {current_hash[:8]}...)")
            
            return needs_update
        except Exception as e:
            logger.error(f"RAG: Error checking hash: {e}")
            return True
    
    def _auto_train_if_needed(self):
        """Auto-train if KB has changed"""
        if self._needs_training():
            start_time = datetime.now()
            logger.info(f"RAG: Training on {len(self.kb.endpoints)} endpoints...")
            
            # Clear existing documents
            self.documents = []
            
            # Add documents from KB
            self.add_documents_from_apis(self.kb.endpoints)
            
            # Save index and hash
            self.save_index(str(self.index_path))
            with open(self.hash_path, 'w') as f:
                f.write(self._get_kb_hash())
            
            elapsed = (datetime.now() - start_time).total_seconds()
            logger.info(f"RAG: Training completed in {elapsed:.2f}s")
        else:
            # Load existing index
            if self.index_path.exists():
                self.load_index(str(self.index_path))
                logger.info(f"RAG: Loaded cached index with {len(self.documents)} documents")
    
    def add_documents_from_apis(self, api_endpoints: Dict[str, Any]):
        """Add one document per API endpoint.

        ponytail: one chunk per endpoint. Measured on the BaNCS spec, the extra
        parameter/keyword chunks ranked worse than the main chunk alone and the
        parameter chunks tripled CPU build time. The main chunk lists the first 5 params.
        """
        from collections import Counter
        counts = Counter(k for ep in api_endpoints.values()
                         if isinstance(ep.get("parameters"), dict) for k in ep["parameters"])
        # headers like Accesstoken or Channel Type sit on nearly every call and make all documents alike
        self._common_params = {k for k, c in counts.items() if c > 0.3 * max(len(api_endpoints), 1)}

        for endpoint_name, endpoint in api_endpoints.items():
            self.documents.append(Document(
                content=self._create_api_document(endpoint_name, endpoint),
                metadata={
                    "endpoint_name": endpoint_name,
                    "method": endpoint.get("method"),
                    "path": endpoint.get("url"),
                    "category": endpoint.get("category"),
                    "tags": endpoint.get("tags", []),
                    "chunk_type": "main"
                },
                chunk_id=f"api_{endpoint_name}_main"
            ))

        # Generate embeddings for all documents
        self._generate_embeddings()
        logger.info(f"Added {len(self.documents)} document chunks from {len(api_endpoints)} APIs")
    
    def _create_api_document(self, name: str, endpoint: Dict[str, Any]) -> str:
        """Searchable text for one endpoint: what it does in plain words, nothing every endpoint shares.

        Measured on 30 developer questions (tests/test_retrieval.py): top-3 hit rate 0.53 with the old
        "API Endpoint/Method/Path/.../Authentication" template, 0.80 with this text, same model.
        """
        import re

        # AMBT0119UpdCashBlckIntfUsingPUT -> "update cash block intf"
        core = re.sub(r'Using(GET|POST|PUT|DELETE|PATCH)(_\d+)?$', '', name)
        core = re.sub(r'^[A-Z]{2,6}\d{2,5}', '', core)          # AMBT2020, CRET0601 ...
        core = re.sub(r'^[A-Z]{3,6}(?=[A-Z][a-z])', '', core)     # AMBT, RSTBT ... without digits
        words = []
        for tok in re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b|_)|[0-9]+', core):
            low = tok.lower()
            if low not in ("post", "get", "put", "delete", "using", "wrapper"):
                words.append(self.ABBREVIATIONS.get(low, low))
        title = " ".join(words)

        parts = [title + "." if title else ""]
        desc = (endpoint.get("description") or "").strip()
        if desc and desc.lower().replace(" ", "") != title.lower().replace(" ", ""):
            parts.append(desc.rstrip(".") + ".")

        segments = [seg for seg in (endpoint.get("url") or "").split("/")
                    if seg and not seg.startswith("{") and not seg.isdigit() and seg.lower() != "core"]
        path_text = " ".join(re.sub(r'([a-z])([A-Z])', r'\1 \2', seg) for seg in segments)
        parts.append(f"{endpoint.get('method', 'GET')} {path_text}.")

        category = endpoint.get("category")
        if category and category != "general":
            parts.append(f"Area: {category}.")

        params = endpoint.get("parameters")
        if isinstance(params, dict):
            common = getattr(self, "_common_params", set())
            fields = [re.sub(r'([a-z])([A-Z])', r'\1 \2', k) for k in params if k not in common][:8]
            if fields:
                parts.append("Fields: " + ", ".join(fields) + ".")

        return " ".join(p for p in parts if p)

    def _generate_embeddings(self):
        """Generate embeddings for all documents"""
        # Batch encode all documents
        texts = [doc.content for doc in self.documents]
        
        # Process in batches for memory efficiency
        batch_size = 32
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_embeddings = self.embedding_model.encode(
                batch_texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True  # L2 normalization
            )
            all_embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(all_embeddings).astype(np.float32)

        # Store embeddings
        for doc, embedding in zip(self.documents, embeddings):
            doc.embedding = embedding
        
        self.embeddings_matrix = embeddings
    
    def search(
        self, 
        query: str, 
        top_k: int = 5,
        filter_category: Optional[str] = None,
        min_score: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        """Search for relevant documents.

        Returns only matches at or above MIN_SCORE (or ``min_score``), so weak queries come back
        empty and callers can fall back to keyword search. The coding agent passes ``min_score=0``:
        it reads the descriptions and judges relevance itself, so it wants the top hits regardless.
        """
        floor = self.MIN_SCORE if min_score is None else min_score

        # bge models expect this instruction on short retrieval queries (not on documents)
        query_embedding = self.embedding_model.encode(
            self.QUERY_PREFIX + query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        # Embeddings are L2-normalized, so a dot product is the cosine similarity
        similarities = self.embeddings_matrix @ query_embedding
        
        # Apply category filter if specified
        if filter_category:
            for i, doc in enumerate(self.documents):
                if doc.metadata.get("category") != filter_category:
                    similarities[i] = -1
        
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return [(self.documents[i], float(similarities[i]))
                for i in top_indices if similarities[i] >= floor]
    
    def save_index(self, path: str):
        """Save RAG index to disk"""
        data = {
            "documents": self.documents,
            "embeddings_matrix": self.embeddings_matrix,
            "model_name": self.embedding_model_name,
        }
        
        with open(path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        logger.info(f"Saved RAG index to {path} ({len(self.documents)} documents)")
    
    def load_index(self, path: str):
        """Load RAG index from disk"""
        with open(path, "rb") as f:
            data = pickle.load(f)
        
        self.documents = data["documents"]
        self.embeddings_matrix = data["embeddings_matrix"]

        logger.info(f"Loaded RAG index from {path} ({len(self.documents)} documents)")
