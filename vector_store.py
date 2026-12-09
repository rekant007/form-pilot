from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

CHROMA_DIR = Path(__file__).resolve().parent / ".chroma_db"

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

# Extra descriptive context indexed per standard field so paraphrased questions match well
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


class LocalSemanticEmbeddingFunction(EmbeddingFunction[Documents]):
    """Fast, offline 384-dim dense semantic + lexical embeddings for ChromaDB."""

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

    def _hash_into(self, vec: np.ndarray, key: str, weight: float, start: int, span: int) -> None:
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = start + (h % span)
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        raw_tokens = _tokenize(text)
        tokens = [t for t in raw_tokens if t not in QUERY_STOP_WORDS] or raw_tokens
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()

        # 1. Word unigrams & bigrams into lexical subspace
        for tok in tokens:
            self._hash_into(vec, f"w:{tok}", 1.1, 0, self.lexical_dim)
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    self._hash_into(vec, f"c:{tok[i:i+3]}", 0.2, 0, self.lexical_dim)

        for i in range(len(tokens) - 1):
            self._hash_into(vec, f"b:{tokens[i]}_{tokens[i+1]}", 0.8, 0, self.lexical_dim)

        # 2. Semantic concept clusters into concept subspace
        token_set = set(tokens)
        for cluster_idx, (_cluster_name, vocab) in enumerate(SEMANTIC_CLUSTERS):
            hits = len(token_set & vocab)
            if hits > 0:
                slot = self.lexical_dim + (cluster_idx * 4) % self.concept_dim
                vec[slot] += 3.5 * min(hits, 3)
                vec[self.lexical_dim + ((cluster_idx * 4 + 1) % self.concept_dim)] += 1.5 * min(hits, 2)

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_one(str(doc)) for doc in input]


class ProfileVectorStore:
    """ChromaDB-backed persistent vector store for profile fields and learned mappings."""

    def __init__(self, persist_dir: Path = CHROMA_DIR) -> None:
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._ef = LocalSemanticEmbeddingFunction()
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

    def sync_profile(self, entries: list[dict[str, Any]]) -> int:
        """Index all populated profile entries into ChromaDB and prune removed keys."""
        existing = self._profile_col.get()
        existing_ids = set(existing.get("ids", []))
        target_ids = {str(e["id"]) for e in entries}

        stale_ids = list(existing_ids - target_ids)
        if stale_ids:
            self._profile_col.delete(ids=stale_ids)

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

        self._profile_col.upsert(ids=ids, documents=docs, metadatas=metadatas)
        return len(ids)

    def learn_mapping(self, question: str, field_id: str, display: str) -> dict[str, Any]:
        """Store a user-taught question -> profile field embedding in ChromaDB."""
        clean_q = question.strip()
        mapping_id = hashlib.sha1(clean_q.lower().encode("utf-8")).hexdigest()[:16]
        metadata = {
            "question": clean_q,
            "field_id": field_id,
            "display": display,
        }
        self._learned_col.upsert(ids=[mapping_id], documents=[clean_q], metadatas=[metadata])
        return {"id": mapping_id, **metadata}

    def list_learned_mappings(self) -> list[dict[str, Any]]:
        data = self._learned_col.get()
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
        existing = self._learned_col.get(ids=[mapping_id])
        if not existing.get("ids"):
            return False
        self._learned_col.delete(ids=[mapping_id])
        return True

    def get_status(self) -> dict[str, Any]:
        return {
            "engine": "ChromaDB",
            "path": str(self.persist_dir),
            "embedding_model": self._ef.name(),
            "profile_vectors": self._profile_col.count(),
            "learned_vectors": self._learned_col.count(),
            "learned_mappings": self.list_learned_mappings(),
        }

    def query_match(
        self,
        question_label: str,
        entries: list[dict[str, Any]],
        min_similarity: float = 0.55,
    ) -> tuple[str | None, str | None, float, str]:
        """Query learned_mappings first, then profile_fields via ChromaDB vector similarity."""
        clean_q = question_label.replace("*", "").strip()
        if not clean_q or not entries:
            return None, None, 0.0, ""

        entry_by_id = {str(e["id"]): e for e in entries}
        q_tokens = set(_tokenize(clean_q))

        # 1. Check learned_mappings collection (user-taught semantic phrasing)
        learned_count = self._learned_col.count()
        if learned_count > 0:
            res = self._learned_col.query(
                query_texts=[clean_q],
                n_results=min(3, learned_count),
            )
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
        prof_count = self._profile_col.count()
        if prof_count == 0:
            return None, None, 0.0, ""

        res = self._profile_col.query(
            query_texts=[clean_q],
            n_results=min(4, prof_count),
        )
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
