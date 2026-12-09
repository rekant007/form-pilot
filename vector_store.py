from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

try:
    import chromadb
    from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

    HAS_CHROMADB = True
except ImportError:
    chromadb = None  # type: ignore[assignment]
    Documents = list[str]  # type: ignore[misc,assignment]
    Embeddings = list[list[float]]  # type: ignore[misc,assignment]
    EmbeddingFunction = object  # type: ignore[misc,assignment]
    HAS_CHROMADB = False


def get_runtime_data_dir() -> Path:
    """Return a writable directory for runtime storage (local project dir or /tmp on Vercel)."""
    base_dir = Path(__file__).resolve().parent
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        tmp_dir = Path(tempfile.gettempdir()) / "formpilot_data"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir
    try:
        test_file = base_dir / ".write_test"
        test_file.touch(exist_ok=True)
        test_file.unlink(missing_ok=True)
        return base_dir
    except OSError:
        tmp_dir = Path(tempfile.gettempdir()) / "formpilot_data"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir


DATA_DIR = get_runtime_data_dir()
CHROMA_DIR = DATA_DIR / ".chroma_db"
SQLITE_VEC_PATH = DATA_DIR / "vectors.sqlite3"

# Semantic concept clusters used to enrich local dense embeddings (zero external model download)
SEMANTIC_CLUSTERS: list[tuple[str, set[str]]] = [
    ("identity_person", {"name", "full", "fullname", "candidate", "student", "applicant", "participant", "person", "identity", "your"}),
    ("first_name", {"first", "given", "forename", "fname"}),
    ("last_name", {"last", "surname", "family", "lname"}),
    ("email", {"email", "mail", "gmail", "electronic", "inbox"}),
    ("phone", {"phone", "mobile", "contact", "whatsapp", "telephone", "tel", "cell", "call", "reach", "sms", "number"}),
    ("organization", {"college", "university", "institute", "institution", "school", "campus", "studies", "studying", "pursue", "pursuing", "company", "organization", "organisation", "employer", "workplace", "academy"}),
    ("roll_id", {"roll", "registration", "reg", "usn", "prn", "enrollment", "enrolment", "admission", "sap", "id", "identifier", "matric"}),
    ("course", {"course", "degree", "program", "programme", "bca", "btech", "mtech", "mca", "bsc", "bba", "diploma", "qualification", "education"}),
    ("branch", {"branch", "department", "dept", "stream", "specialization", "specialisation", "discipline", "major", "engineering", "faculty"}),
    ("semester", {"semester", "sem", "term", "trimester"}),
    ("section", {"section", "sec", "batch", "division", "div", "group", "class", "cohort"}),
    ("bus_route", {"bus", "route", "transport", "transportation", "shuttle", "pickup", "stop", "commute", "vehicle"}),
    ("linkedin", {"linkedin", "professional", "network", "networking"}),
    ("github", {"github", "git", "repository", "repositories", "repo", "code", "coding", "developer", "open", "source"}),
    ("portfolio", {"portfolio", "website", "site", "web", "blog", "showcase", "homepage", "resume", "cv", "link"}),
    ("city", {"city", "town", "hometown", "location", "residence", "reside", "live", "living", "place", "stay"}),
    ("grades", {"cgpa", "gpa", "sgpa", "percentage", "marks", "score", "grade", "grades", "pointer"}),
    ("grad_year", {"graduation", "graduate", "passing", "passout", "completion", "year"}),
    ("gender", {"gender", "sex", "pronouns"}),
]

FIELD_SEMANTIC_DESCRIPTIONS: dict[str, str] = {
    "full_name": "Full Name of candidate, student, applicant, participant, your complete name",
    "first_name": "First Name, given name, forename",
    "last_name": "Last Name, surname, family name",
    "email": "Email address, personal email, college email, official mail id, gmail",
    "phone": "Phone number, mobile number, WhatsApp contact, how to reach or call you, telephone",
    "organization": "College or University or School or Company or Organization name where you study or work",
    "roll_number": "Roll number, student ID, university registration number, enrollment number, employee ID",
    "course": "Course or Degree program such as BCA, BTech, MCA, BSc, academic qualification",
    "branch": "Branch or Department, engineering stream, specialization, academic discipline or major",
    "semester": "Current semester, sem, academic term of study",
    "section": "Class section, division, batch, study group",
    "bus_route": "College bus route number, transport pickup stop, shuttle route",
    "linkedin": "LinkedIn profile URL, professional social network link",
    "github": "GitHub profile URL, code repositories link, developer account",
    "portfolio": "Portfolio website URL, personal site, blog, online resume link",
    "city": "City, hometown, current location, place of residence where you live",
}

NEGATIVE_GUARDS: dict[str, set[str]] = {
    "full_name": {"father", "mother", "guardian", "parent", "spouse", "emergency", "company", "college", "school", "university", "team", "project", "mentor", "manager", "teacher", "friend", "reference"},
    "first_name": {"father", "mother", "guardian", "parent", "spouse", "emergency", "company", "college", "school", "university", "team", "project", "mentor", "manager", "teacher", "friend", "reference"},
    "last_name": {"father", "mother", "guardian", "parent", "spouse", "emergency", "company", "college", "school", "university", "team", "project", "mentor", "manager", "teacher", "friend", "reference"},
    "phone": {"emergency", "parent", "father", "mother", "guardian", "alternate", "secondary"},
    "email": {"parent", "father", "mother", "guardian", "manager", "hr", "alternate", "secondary"},
    "city": {"birth", "college", "company", "office"},
}

QUERY_STOP_WORDS = {
    "where", "do", "you", "your", "currently", "how", "can", "we", "what", "which",
    "is", "are", "the", "a", "an", "to", "for", "of", "in", "on", "or", "and",
    "via", "with", "this", "that", "please", "enter", "provide", "tell", "us", "my",
    "here", "if", "any", "give", "share", "mention",
}


def _tokenize(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    return [t for t in cleaned.split() if t]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class LocalSemanticEmbeddingFunction(EmbeddingFunction):  # type: ignore[misc]
    """Fast, offline 384-dim dense semantic + lexical embeddings (zero numpy/model-download required)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.lexical_dim = 256
        self.concept_dim = dim - self.lexical_dim

    @staticmethod
    def name() -> str:
        return "formpilot_local_semantic_v1"

    def get_config(self) -> dict[str, Any]:
        return {"dim": self.dim}

    @classmethod
    def build_from_config(cls, config: dict[str, Any]) -> LocalSemanticEmbeddingFunction:
        return cls(dim=int(config.get("dim", 384)))

    def _hash_into(self, vec: list[float], key: str, weight: float, start: int, span: int) -> None:
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = start + (h % span)
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        raw_tokens = _tokenize(text)
        tokens = [t for t in raw_tokens if t not in QUERY_STOP_WORDS] or raw_tokens
        if not tokens:
            vec[0] = 1.0
            return vec

        for tok in tokens:
            self._hash_into(vec, f"w:{tok}", 1.1, 0, self.lexical_dim)
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    self._hash_into(vec, f"c:{tok[i:i+3]}", 0.2, 0, self.lexical_dim)

        for i in range(len(tokens) - 1):
            self._hash_into(vec, f"b:{tokens[i]}_{tokens[i+1]}", 0.8, 0, self.lexical_dim)

        token_set = set(tokens)
        for cluster_idx, (_cluster_name, vocab) in enumerate(SEMANTIC_CLUSTERS):
            hits = len(token_set & vocab)
            if hits > 0:
                slot = self.lexical_dim + (cluster_idx * 4) % self.concept_dim
                vec[slot] += 3.5 * min(hits, 3)
                vec[self.lexical_dim + ((cluster_idx * 4 + 1) % self.concept_dim)] += 1.5 * min(hits, 2)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        else:
            vec[0] = 1.0
        return vec

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_one(str(doc)) for doc in input]


class _SQLiteVectorBackend:
    """Lightweight SQLite + cosine vector backend when ChromaDB is not installed (e.g., Vercel)."""

    def __init__(self, db_path: Path, ef: LocalSemanticEmbeddingFunction) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ef = ef
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vectors (
                    collection TEXT NOT NULL,
                    id TEXT NOT NULL,
                    document TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    PRIMARY KEY (collection, id)
                )
                """
            )

    def count(self, collection: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM vectors WHERE collection = ?", (collection,)
            ).fetchone()
            return int(row[0]) if row else 0

    def get(self, collection: str) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, metadata FROM vectors WHERE collection = ?", (collection,)
            ).fetchall()
        return {
            "ids": [r[0] for r in rows],
            "metadatas": [json.loads(r[1]) for r in rows],
        }

    def upsert(
        self,
        collection: str,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        embeddings = [self._ef._embed_one(str(doc)) for doc in documents]
        with self._connect() as conn:
            for vid, doc, meta, emb in zip(ids, documents, metadatas, embeddings):
                conn.execute(
                    """
                    INSERT INTO vectors (collection, id, document, metadata, embedding)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(collection, id) DO UPDATE SET
                        document = excluded.document,
                        metadata = excluded.metadata,
                        embedding = excluded.embedding
                    """,
                    (collection, vid, doc, json.dumps(meta), json.dumps(emb)),
                )

    def delete(self, collection: str, ids: list[str]) -> None:
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as conn:
            conn.execute(
                f"DELETE FROM vectors WHERE collection = ? AND id IN ({placeholders})",
                [collection, *ids],
            )

    def query(self, collection: str, query_text: str, n_results: int = 4) -> dict[str, Any]:
        q_emb = self._ef._embed_one(query_text)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, metadata, embedding FROM vectors WHERE collection = ?",
                (collection,),
            ).fetchall()

        scored: list[tuple[float, str, dict[str, Any]]] = []
        for vid, meta_json, emb_json in rows:
            emb = json.loads(emb_json)
            sim = _cosine_similarity(q_emb, emb)
            dist = max(0.0, 1.0 - sim)
            scored.append((dist, vid, json.loads(meta_json)))

        scored.sort(key=lambda item: item[0])
        top = scored[:n_results]
        return {
            "ids": [[item[1] for item in top]],
            "distances": [[item[0] for item in top]],
            "metadatas": [[item[2] for item in top]],
        }


class ProfileVectorStore:
    """Persistent vector store using ChromaDB locally and SQLite cosine vectors in serverless."""

    def __init__(self, persist_dir: Path = CHROMA_DIR) -> None:
        self.persist_dir = persist_dir
        self._ef = LocalSemanticEmbeddingFunction()

        if HAS_CHROMADB and chromadb is not None:
            self.engine_name = "ChromaDB"
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._profile_col = self._client.get_or_create_collection(
                name="profile_fields",
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine"},
            )
            self._learned_col = self._client.get_or_create_collection(
                name="learned_mappings",
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine"},
            )
            self._sqlite_backend: _SQLiteVectorBackend | None = None
        else:
            self.engine_name = "SQLite-Vector"
            self._client = None
            self._profile_col = None
            self._learned_col = None
            self._sqlite_backend = _SQLiteVectorBackend(
                db_path=self.persist_dir.parent / "vectors.sqlite3",
                ef=self._ef,
            )

    def sync_profile(self, entries: list[dict[str, Any]]) -> int:
        """Index all populated profile entries into the vector store and prune removed keys."""
        if self._profile_col is not None:
            existing = self._profile_col.get()
        else:
            existing = self._sqlite_backend.get("profile_fields")  # type: ignore[union-attr]

        existing_ids = set(existing.get("ids", []))
        target_ids = {str(e["id"]) for e in entries}
        stale_ids = list(existing_ids - target_ids)

        if stale_ids:
            if self._profile_col is not None:
                self._profile_col.delete(ids=stale_ids)
            else:
                self._sqlite_backend.delete("profile_fields", stale_ids)  # type: ignore[union-attr]

        if not entries:
            return 0

        ids: list[str] = []
        docs: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for entry in entries:
            field_id = str(entry["id"])
            display = str(entry["display"])
            extra = FIELD_SEMANTIC_DESCRIPTIONS.get(field_id, "")
            if not extra:
                extra = " ".join(entry.get("aliases", [])[:4])
            doc = f"{display}: {extra}".strip()
            ids.append(field_id)
            docs.append(doc)
            metadatas.append(
                {
                    "field_id": field_id,
                    "display": display,
                    "is_custom": bool(entry.get("is_custom", False)),
                }
            )

        if self._profile_col is not None:
            self._profile_col.upsert(ids=ids, documents=docs, metadatas=metadatas)
        else:
            self._sqlite_backend.upsert("profile_fields", ids, docs, metadatas)  # type: ignore[union-attr]
        return len(ids)

    def learn_mapping(self, question: str, field_id: str, display: str) -> dict[str, Any]:
        """Store a user-taught question -> profile field embedding."""
        clean_q = question.strip()
        mapping_id = hashlib.sha1(clean_q.lower().encode("utf-8")).hexdigest()[:16]
        metadata = {
            "question": clean_q,
            "field_id": field_id,
            "display": display,
        }
        if self._learned_col is not None:
            self._learned_col.upsert(ids=[mapping_id], documents=[clean_q], metadatas=[metadata])
        else:
            self._sqlite_backend.upsert("learned_mappings", [mapping_id], [clean_q], [metadata])  # type: ignore[union-attr]
        return {"id": mapping_id, **metadata}

    def list_learned_mappings(self) -> list[dict[str, Any]]:
        if self._learned_col is not None:
            data = self._learned_col.get()
        else:
            data = self._sqlite_backend.get("learned_mappings")  # type: ignore[union-attr]

        ids = data.get("ids", [])
        metas = data.get("metadatas", [])
        items: list[dict[str, Any]] = []
        for idx, mid in enumerate(ids):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            items.append(
                {
                    "id": mid,
                    "question": meta.get("question", ""),
                    "field_id": meta.get("field_id", ""),
                    "display": meta.get("display", ""),
                }
            )
        return items

    def delete_learned_mapping(self, mapping_id: str) -> bool:
        if self._learned_col is not None:
            existing = self._learned_col.get(ids=[mapping_id])
            if not existing.get("ids"):
                return False
            self._learned_col.delete(ids=[mapping_id])
            return True
        existing = self._sqlite_backend.get("learned_mappings")  # type: ignore[union-attr]
        if mapping_id not in existing.get("ids", []):
            return False
        self._sqlite_backend.delete("learned_mappings", [mapping_id])  # type: ignore[union-attr]
        return True

    def get_status(self) -> dict[str, Any]:
        if self._profile_col is not None and self._learned_col is not None:
            prof_count = self._profile_col.count()
            learned_count = self._learned_col.count()
            path_str = str(self.persist_dir)
        else:
            prof_count = self._sqlite_backend.count("profile_fields")  # type: ignore[union-attr]
            learned_count = self._sqlite_backend.count("learned_mappings")  # type: ignore[union-attr]
            path_str = str(self._sqlite_backend.db_path)  # type: ignore[union-attr]

        return {
            "engine": self.engine_name,
            "path": path_str,
            "embedding_model": self._ef.name(),
            "profile_vectors": prof_count,
            "learned_vectors": learned_count,
            "learned_mappings": self.list_learned_mappings(),
        }

    def query_match(
        self,
        question_label: str,
        entries: list[dict[str, Any]],
        min_similarity: float = 0.55,
    ) -> tuple[str | None, str | None, float, str]:
        """Query learned_mappings first, then profile_fields via vector similarity."""
        clean_q = question_label.replace("*", "").strip()
        if not clean_q or not entries:
            return None, None, 0.0, ""

        entry_by_id = {str(e["id"]): e for e in entries}
        q_tokens = set(_tokenize(clean_q))

        # 1. Check learned_mappings collection
        learned_count = (
            self._learned_col.count()
            if self._learned_col is not None
            else self._sqlite_backend.count("learned_mappings")  # type: ignore[union-attr]
        )
        if learned_count > 0:
            if self._learned_col is not None:
                res = self._learned_col.query(query_texts=[clean_q], n_results=min(3, learned_count))
            else:
                res = self._sqlite_backend.query("learned_mappings", clean_q, n_results=min(3, learned_count))  # type: ignore[union-attr]

            ids_list = (res.get("ids") or [[]])[0]
            dists_list = (res.get("distances") or [[]])[0]
            metas_list = (res.get("metadatas") or [[]])[0]
            for i, _mid in enumerate(ids_list):
                dist = float(dists_list[i]) if i < len(dists_list) else 1.0
                sim = max(0.0, min(1.0, 1.0 - dist))
                meta = metas_list[i] if i < len(metas_list) and metas_list[i] else {}
                fid = str(meta.get("field_id", ""))
                if sim >= 0.72 and fid in entry_by_id:
                    entry = entry_by_id[fid]
                    return entry["display"], entry["value"], round(sim, 3), "learned_vector"

        # 2. Query profile_fields collection
        prof_count = (
            self._profile_col.count()
            if self._profile_col is not None
            else self._sqlite_backend.count("profile_fields")  # type: ignore[union-attr]
        )
        if prof_count == 0:
            return None, None, 0.0, ""

        if self._profile_col is not None:
            res = self._profile_col.query(query_texts=[clean_q], n_results=min(4, prof_count))
        else:
            res = self._sqlite_backend.query("profile_fields", clean_q, n_results=min(4, prof_count))  # type: ignore[union-attr]

        ids_list = (res.get("ids") or [[]])[0]
        dists_list = (res.get("distances") or [[]])[0]

        for i, fid in enumerate(ids_list):
            if fid not in entry_by_id:
                continue
            negatives = NEGATIVE_GUARDS.get(fid, set())
            if negatives and (q_tokens & negatives):
                entry_aliases = " ".join(entry_by_id[fid].get("aliases", []))
                if not any(tok in entry_aliases for tok in (q_tokens & negatives)):
                    continue

            dist = float(dists_list[i]) if i < len(dists_list) else 1.0
            sim = max(0.0, min(1.0, 1.0 - dist))
            if sim >= min_similarity:
                entry = entry_by_id[fid]
                return entry["display"], entry["value"], round(sim, 3), "vector"

        return None, None, 0.0, ""


vector_store = ProfileVectorStore()
