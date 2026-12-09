from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from filler import HAS_PLAYWRIGHT, automator, build_profile_entries, hybrid_match_question
from vector_store import get_runtime_data_dir, vector_store

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = get_runtime_data_dir()
PROFILE_PATH = DATA_DIR / "profile.json"
HISTORY_PATH = DATA_DIR / "history.json"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

DEFAULT_PROFILE: dict[str, Any] = {
    "full_name": "",
    "email": "",
    "phone": "",
    "organization": "",
    "roll_number": "",
    "course": "",
    "branch": "",
    "semester": "",
    "section": "",
    "bus_route": "",
    "linkedin": "",
    "github": "",
    "portfolio": "",
    "city": "",
    "custom_fields": [],
}


class CustomField(BaseModel):
    key: str = Field(default="", max_length=120)
    value: str = Field(default="", max_length=2000)


class ProfilePayload(BaseModel):
    full_name: str = ""
    email: str = ""
    phone: str = ""
    organization: str = ""
    roll_number: str = ""
    course: str = ""
    branch: str = ""
    semester: str = ""
    section: str = ""
    bus_route: str = ""
    linkedin: str = ""
    github: str = ""
    portfolio: str = ""
    city: str = ""
    custom_fields: list[CustomField] = Field(default_factory=list)


class AutofillRequest(BaseModel):
    url: str
    auto_submit: bool = False
    profile: dict[str, Any] | None = None


class VectorLearnRequest(BaseModel):
    question: str
    field_id: str
    profile: dict[str, Any] | None = None


class VectorSearchRequest(BaseModel):
    question: str
    profile: dict[str, Any] | None = None


def load_profile() -> dict[str, Any]:
    """Load profile data from profile.json or return default schema."""
    if not PROFILE_PATH.exists():
        return dict(DEFAULT_PROFILE, custom_fields=[])
    try:
        data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        merged = dict(DEFAULT_PROFILE)
        for key in DEFAULT_PROFILE:
            if key in data:
                merged[key] = data[key]
        if not isinstance(merged.get("custom_fields"), list):
            merged["custom_fields"] = []
        return merged
    except Exception:
        return dict(DEFAULT_PROFILE, custom_fields=[])


def save_profile(data: dict[str, Any]) -> dict[str, Any]:
    """Persist cleaned profile data into profile.json."""
    cleaned_custom = [
        {"key": str(item.get("key", "")).strip(), "value": str(item.get("value", "")).strip()}
        for item in data.get("custom_fields", [])
        if str(item.get("key", "")).strip() or str(item.get("value", "")).strip()
    ]
    payload = {
        "full_name": str(data.get("full_name", "")).strip(),
        "email": str(data.get("email", "")).strip(),
        "phone": str(data.get("phone", "")).strip(),
        "organization": str(data.get("organization", "")).strip(),
        "roll_number": str(data.get("roll_number", "")).strip(),
        "course": str(data.get("course", "")).strip(),
        "branch": str(data.get("branch", "")).strip(),
        "semester": str(data.get("semester", "")).strip(),
        "section": str(data.get("section", "")).strip(),
        "bus_route": str(data.get("bus_route", "")).strip(),
        "linkedin": str(data.get("linkedin", "")).strip(),
        "github": str(data.get("github", "")).strip(),
        "portfolio": str(data.get("portfolio", "")).strip(),
        "city": str(data.get("city", "")).strip(),
        "custom_fields": cleaned_custom,
    }
    PROFILE_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def validate_google_form_url(raw_url: str) -> str:
    url = raw_url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="Please enter a Google Form URL.")
    if not url.startswith(("http://", "https://")):
        url = f"https://{url}"
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if not any(domain in host for domain in ("docs.google.com", "forms.gle")):
        raise HTTPException(
            status_code=400,
            detail="URL must be a Google Form link (docs.google.com/forms or forms.gle).",
        )
    return url


app = FastAPI(title="Google Form Auto-Filler", version="1.0.0")
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
@app.get("/profile", response_class=HTMLResponse)
@app.get("/history", response_class=HTMLResponse)
@app.get("/vectors", response_class=HTMLResponse)
async def serve_dashboard() -> HTMLResponse:
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Frontend template not found.")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


def load_history() -> list[dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def append_history(entry: dict[str, Any]) -> None:
    items = load_history()
    items.insert(0, entry)
    HISTORY_PATH.write_text(json.dumps(items[:30], indent=2, ensure_ascii=False), encoding="utf-8")


@app.get("/api/history")
async def get_history() -> dict[str, Any]:
    return {"history": load_history()}


@app.delete("/api/history")
async def clear_history() -> dict[str, str]:
    if HISTORY_PATH.exists():
        HISTORY_PATH.unlink()
    return {"message": "History cleared"}


@app.get("/api/profile")
async def get_profile() -> dict[str, Any]:
    return {"profile": load_profile(), "exists": PROFILE_PATH.exists()}


@app.post("/api/profile")
async def update_profile(payload: ProfilePayload) -> dict[str, Any]:
    saved = save_profile(payload.model_dump())
    entries = build_profile_entries(saved)
    indexed_count = await asyncio.to_thread(vector_store.sync_profile, entries)
    return {
        "message": f"Profile saved to profile.json ({indexed_count} vector embeddings synced)",
        "profile": saved,
        "indexed_vectors": indexed_count,
    }


@app.get("/api/vector-status")
async def get_vector_status() -> dict[str, Any]:
    profile = load_profile()
    entries = build_profile_entries(profile)
    if vector_store.get_status()["profile_vectors"] == 0 and entries:
        await asyncio.to_thread(vector_store.sync_profile, entries)
    status = await asyncio.to_thread(vector_store.get_status)
    status["available_fields"] = [
        {"id": e["id"], "display": e["display"]} for e in entries
    ]
    return status


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    is_cloud = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME") or not HAS_PLAYWRIGHT)
    return {
        "ok": True,
        "runtime_mode": "cloud_prefill" if is_cloud else "local_playwright",
        "vector_engine": vector_store.engine_name,
    }


@app.post("/api/vector-learn")
async def learn_vector_mapping(request: VectorLearnRequest) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question text is required.")
    profile = save_profile(request.profile) if request.profile else load_profile()
    entries = build_profile_entries(profile)
    target = next((e for e in entries if str(e["id"]) == request.field_id), None)
    if target is None:
        raise HTTPException(status_code=400, detail="Selected profile field has no saved value yet.")
    mapping = await asyncio.to_thread(
        vector_store.learn_mapping, question, str(target["id"]), str(target["display"])
    )
    return {"message": f"Taught Vector DB: '{question}' -> {target['display']}", "mapping": mapping}


@app.delete("/api/vector-learn/{mapping_id}")
async def remove_vector_mapping(mapping_id: str) -> dict[str, Any]:
    removed = await asyncio.to_thread(vector_store.delete_learned_mapping, mapping_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Learned mapping not found.")
    return {"message": "Learned mapping deleted"}


@app.post("/api/vector-search")
async def test_vector_search(request: VectorSearchRequest) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Enter a sample question to test.")
    profile = save_profile(request.profile) if request.profile else load_profile()
    entries = build_profile_entries(profile)
    await asyncio.to_thread(vector_store.sync_profile, entries)
    key, value, score, method = await asyncio.to_thread(hybrid_match_question, question, entries)
    return {
        "question": question,
        "matched_key": key,
        "matched_value": value,
        "confidence": score,
        "match_method": method or "unmatched",
    }


@app.get("/api/browser-status")
async def browser_status() -> dict[str, bool]:
    return {
        "browser_open": automator.is_browser_open,
        "can_submit": automator.can_submit,
    }


@app.post("/api/submit-active")
async def submit_active() -> dict[str, Any]:
    return await asyncio.to_thread(automator.submit_active_form)


@app.post("/api/close-browser")
async def close_browser() -> dict[str, Any]:
    closed = await asyncio.to_thread(automator.close_active_session)
    return {
        "closed": closed,
        "browser_open": automator.is_browser_open,
        "can_submit": automator.can_submit,
    }


@app.post("/api/autofill")
async def run_autofill(request: AutofillRequest) -> dict[str, Any]:
    url = validate_google_form_url(request.url)
    profile = save_profile(request.profile) if request.profile else load_profile()

    has_any_data = any(
        bool(str(profile.get(k, "")).strip())
        for k in DEFAULT_PROFILE
        if k != "custom_fields"
    ) or any(
        bool(str(item.get("key", "")).strip() and str(item.get("value", "")).strip())
        for item in profile.get("custom_fields", [])
    )

    if not has_any_data:
        raise HTTPException(
            status_code=400,
            detail="Your profile is empty. Please fill in and save at least one profile field first.",
        )

    report = await asyncio.to_thread(automator.run_autofill, url, profile, request.auto_submit)
    result = report.to_dict()
    append_history(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "url": url,
            "mode": "Auto-Submit" if request.auto_submit else "Fill Only",
            "status": result.get("status", "unknown"),
            "pages_processed": result.get("pages_processed", 0),
            "filled_count": result.get("filled_count", 0),
            "total_fields": result.get("total_fields", 0),
            "message": result.get("message", ""),
        }
    )
    return result
