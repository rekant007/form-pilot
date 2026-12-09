from __future__ import annotations

import json
import os
import queue
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

try:
    from playwright.sync_api import Locator, Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

    HAS_PLAYWRIGHT = True
except ImportError:
    Locator = Any  # type: ignore[misc,assignment]
    Page = Any  # type: ignore[misc,assignment]
    PlaywrightTimeoutError = TimeoutError  # type: ignore[misc,assignment]
    sync_playwright = None  # type: ignore[assignment]
    HAS_PLAYWRIGHT = False

from vector_store import ProfileVectorStore, get_runtime_data_dir, vector_store

BROWSER_DATA_DIR = get_runtime_data_dir() / ".browser_profile"

STOP_WORDS = {
    "your",
    "the",
    "a",
    "an",
    "please",
    "enter",
    "provide",
    "write",
    "type",
    "select",
    "choose",
    "what",
    "is",
    "are",
    "of",
    "for",
    "in",
    "on",
    "to",
    "here",
    "if",
    "any",
    "applicable",
}

# Negative guards prevent common false positives such as "Father's Name" -> "Full Name"
NEGATIVE_KEYWORDS: dict[str, set[str]] = {
    "full_name": {"father", "mother", "guardian", "parent", "spouse", "emergency", "company", "college", "school", "university", "team", "project", "mentor", "manager", "teacher", "friend", "reference"},
    "phone": {"emergency", "parent", "father", "mother", "guardian", "alternate", "secondary"},
    "email": {"parent", "father", "mother", "guardian", "manager", "hr", "alternate", "secondary"},
    "city": {"birth", "college", "company", "office"},
}

STANDARD_FIELD_SPECS: list[dict[str, Any]] = [
    {
        "key": "full_name",
        "display": "Full Name",
        "aliases": [
            "full name",
            "your full name",
            "candidate name",
            "student name",
            "applicant name",
            "participant name",
            "your name",
            "name",
            "fullname",
            "complete name",
        ],
    },
    {
        "key": "email",
        "display": "Email",
        "aliases": [
            "email",
            "email address",
            "e mail",
            "e mail address",
            "email id",
            "mail id",
            "your email",
            "personal email",
            "contact email",
            "college email",
            "official email",
            "gmail",
        ],
    },
    {
        "key": "phone",
        "display": "Phone Number",
        "aliases": [
            "phone",
            "phone number",
            "phone no",
            "mobile",
            "mobile number",
            "mobile no",
            "contact",
            "contact number",
            "contact no",
            "whatsapp",
            "whatsapp number",
            "whatsapp no",
            "telephone",
            "tel",
            "cell",
            "cell number",
        ],
    },
    {
        "key": "organization",
        "display": "College/Company Name",
        "aliases": [
            "college",
            "college name",
            "university",
            "university name",
            "institute",
            "institute name",
            "institution",
            "institution name",
            "school",
            "school name",
            "company",
            "company name",
            "organization",
            "organisation",
            "organization name",
            "organisation name",
            "employer",
            "current company",
            "current organization",
            "college company name",
            "college or company",
        ],
    },
    {
        "key": "roll_number",
        "display": "Roll Number/ID",
        "aliases": [
            "roll number",
            "roll no",
            "roll",
            "roll number id",
            "registration number",
            "registration no",
            "reg no",
            "reg number",
            "student id",
            "college id",
            "university roll number",
            "employee id",
            "emp id",
            "id number",
            "usn",
            "prn",
            "enrollment number",
            "enrolment number",
            "enrollment no",
            "enrolment no",
            "admission number",
            "sap id",
        ],
    },
    {
        "key": "course",
        "display": "Course / Degree",
        "aliases": [
            "course",
            "course name",
            "degree",
            "degree name",
            "program",
            "programme",
            "degree program",
            "course applied",
            "your course",
            "qualification",
            "academic program",
            "course degree",
        ],
    },
    {
        "key": "branch",
        "display": "Branch/Department",
        "aliases": [
            "branch",
            "department",
            "dept",
            "branch department",
            "stream",
            "specialization",
            "specialisation",
            "discipline",
            "major",
            "degree branch",
            "engineering branch",
            "field of study",
        ],
    },
    {
        "key": "semester",
        "display": "Semester",
        "aliases": [
            "semester",
            "sem",
            "current semester",
            "present semester",
            "which semester",
            "current sem",
            "semester year",
            "academic semester",
        ],
    },
    {
        "key": "section",
        "display": "Section",
        "aliases": [
            "section",
            "sec",
            "class section",
            "your section",
            "division",
            "div",
            "batch",
            "section name",
        ],
    },
    {
        "key": "bus_route",
        "display": "Bus Route",
        "aliases": [
            "bus route",
            "bus number",
            "bus no",
            "route",
            "route no",
            "route number",
            "transport route",
            "college bus",
            "bus",
            "bus stop",
        ],
    },
    {
        "key": "linkedin",
        "display": "LinkedIn URL",
        "aliases": [
            "linkedin",
            "linkedin url",
            "linkedin link",
            "linkedin profile",
            "linkedin profile url",
            "linkedin profile link",
            "linked in",
        ],
    },
    {
        "key": "github",
        "display": "GitHub URL",
        "aliases": [
            "github",
            "github url",
            "github link",
            "github profile",
            "github profile url",
            "github id",
            "git hub",
        ],
    },
    {
        "key": "portfolio",
        "display": "Portfolio URL",
        "aliases": [
            "portfolio",
            "portfolio url",
            "portfolio link",
            "portfolio website",
            "website",
            "personal website",
            "personal site",
            "personal url",
            "web link",
            "website url",
        ],
    },
    {
        "key": "city",
        "display": "City",
        "aliases": [
            "city",
            "current city",
            "location",
            "current location",
            "town",
            "hometown",
            "home city",
            "city of residence",
            "place",
        ],
    },
]


@dataclass
class FieldLog:
    page: int
    question: str
    required: bool
    input_type: str
    matched_key: str | None = None
    filled_value: str | None = None
    match_method: str = ""  # keyword | vector | learned_vector
    confidence: float = 0.0
    status: str = "unmatched"  # filled | unmatched | failed | already_filled
    note: str = ""


@dataclass
class AutofillReport:
    status: str  # paused_for_review | submitted | incomplete_required | needs_login | error
    message: str
    url: str
    auto_submit: bool
    pages_processed: int = 0
    total_fields: int = 0
    filled_count: int = 0
    unmatched_count: int = 0
    browser_open: bool = False
    mode: str = "playwright"  # playwright | cloud_prefill
    prefill_url: str = ""
    fields: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_text(text: str) -> str:
    """Normalize form labels and profile keys for comparison."""
    cleaned = text.replace("*", " ").replace("\u00a0", " ")
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def strip_stop_words(normalized: str) -> str:
    tokens = [tok for tok in normalized.split() if tok not in STOP_WORDS]
    return " ".join(tokens) if tokens else normalized


def build_profile_entries(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Build searchable profile entries from standard and custom fields."""
    entries: list[dict[str, Any]] = []

    custom_fields = profile.get("custom_fields", []) or []
    custom_normalized_keys: set[str] = set()
    for item in custom_fields:
        key = str(item.get("key", "")).strip()
        value = str(item.get("value", "")).strip()
        if not key or not value:
            continue
        norm_key = normalize_text(key)
        custom_normalized_keys.add(norm_key)
        entries.append(
            {
                "id": f"custom:{key}",
                "display": key,
                "value": value,
                "aliases": [norm_key, strip_stop_words(norm_key)],
                "priority": 2,
                "is_custom": True,
            }
        )

    for spec in STANDARD_FIELD_SPECS:
        raw_val = str(profile.get(spec["key"], "") or "").strip()
        if not raw_val:
            continue
        entries.append(
            {
                "id": spec["key"],
                "display": spec["display"],
                "value": raw_val,
                "aliases": spec["aliases"],
                "priority": 1,
                "is_custom": False,
            }
        )

    # Helpful derived fields for forms that split First Name / Last Name
    full_name = str(profile.get("full_name", "") or "").strip()
    if full_name:
        parts = full_name.split()
        if len(parts) >= 2:
            if "first name" not in custom_normalized_keys:
                entries.append(
                    {
                        "id": "first_name",
                        "display": "First Name (from Full Name)",
                        "value": parts[0],
                        "aliases": ["first name", "given name", "fname", "forename"],
                        "priority": 2,
                        "is_custom": False,
                    }
                )
            if "last name" not in custom_normalized_keys:
                entries.append(
                    {
                        "id": "last_name",
                        "display": "Last Name (from Full Name)",
                        "value": " ".join(parts[1:]),
                        "aliases": ["last name", "surname", "family name", "lname"],
                        "priority": 2,
                        "is_custom": False,
                    }
                )

    return entries


def match_question_to_profile(
    question_label: str, profile_entries: list[dict[str, Any]]
) -> tuple[str | None, str | None, float]:
    """Match an extracted question label against profile entries using fuzzy/keyword matching."""
    norm_q = normalize_text(question_label)
    if not norm_q:
        return None, None, 0.0

    core_q = strip_stop_words(norm_q)
    q_tokens = set(core_q.split())

    best_score = 0.0
    best_entry: dict[str, Any] | None = None

    for entry in profile_entries:
        entry_id = entry["id"]
        negatives = NEGATIVE_KEYWORDS.get(entry_id, set())
        if negatives and (q_tokens & negatives):
            # Allow only if the alias explicitly includes that negative token (e.g. "college email")
            if not any(token in alias for alias in entry["aliases"] for token in (q_tokens & negatives)):
                continue

        entry_best = 0.0
        for alias in entry["aliases"]:
            if not alias:
                continue
            alias_tokens = set(alias.split())

            # 1. Exact normalized match
            if norm_q == alias or core_q == alias:
                entry_best = max(entry_best, 1.0)
                continue

            # 2. Phrase containment (require multi-char match to avoid noise)
            if len(alias) >= 4 and (f" {alias} " in f" {norm_q} " or f" {alias} " in f" {core_q} "):
                coverage = len(alias_tokens) / max(len(q_tokens), 1)
                entry_best = max(entry_best, 0.85 + 0.1 * min(coverage, 1.0))

            # 3. Token overlap (Jaccard-like)
            if alias_tokens and q_tokens:
                overlap = len(alias_tokens & q_tokens)
                if overlap > 0:
                    jaccard = overlap / len(alias_tokens | q_tokens)
                    recall = overlap / len(alias_tokens)
                    if recall == 1.0:
                        entry_best = max(entry_best, 0.78 + 0.15 * jaccard)
                    elif jaccard >= 0.5:
                        entry_best = max(entry_best, 0.72 * jaccard + 0.2)

            # 4. SequenceMatcher fuzzy ratio
            seq_full = SequenceMatcher(None, norm_q, alias).ratio()
            seq_core = SequenceMatcher(None, core_q, alias).ratio()
            entry_best = max(entry_best, seq_full, seq_core)

        # Give custom fields and specific derived fields a tiny tie-breaker edge
        weighted_score = entry_best + (0.02 if entry["priority"] > 1 else 0.0)
        if entry_best >= 0.72 and weighted_score > best_score:
            best_score = weighted_score
            best_entry = entry

    if best_entry is None:
        return None, None, 0.0

    return best_entry["display"], best_entry["value"], round(min(best_score, 1.0), 3)


def hybrid_match_question(
    question_label: str,
    entries: list[dict[str, Any]],
    vs: ProfileVectorStore = vector_store,
) -> tuple[str | None, str | None, float, str]:
    """Combine exact/fuzzy keyword matching with ChromaDB semantic vector search."""
    kw_key, kw_val, kw_score = match_question_to_profile(question_label, entries)
    vec_key, vec_val, vec_score, vec_method = vs.query_match(question_label, entries)

    # User-taught learned vector mappings take priority
    if vec_method == "learned_vector" and vec_val:
        return vec_key, vec_val, vec_score, vec_method

    if kw_val and kw_score >= 0.80:
        return kw_key, kw_val, kw_score, "keyword"

    if vec_val:
        return vec_key, vec_val, vec_score, vec_method

    if kw_val:
        return kw_key, kw_val, kw_score, "keyword"

    return None, None, 0.0, ""


def find_best_option_indices(
    target_value: str, option_labels: list[str], multi: bool = False
) -> list[int]:
    """Match a profile value against radio, checkbox, or dropdown options."""
    if not option_labels or not target_value.strip():
        return []

    raw_parts = (
        [p.strip() for p in re.split(r"[,;|]", target_value) if p.strip()]
        if multi
        else [target_value.strip()]
    )

    matched_indices: list[int] = []
    norm_options = [normalize_text(opt) for opt in option_labels]

    for part in raw_parts:
        norm_part = normalize_text(part)
        if not norm_part:
            continue

        # Exact match first
        exact_idx = next((i for i, opt in enumerate(norm_options) if opt == norm_part), None)
        if exact_idx is not None:
            if exact_idx not in matched_indices:
                matched_indices.append(exact_idx)
            continue

        # Substring or fuzzy match (with word/ordinal boundary safety for short values like "4")
        best_idx = None
        best_score = 0.0
        for i, opt in enumerate(norm_options):
            if not opt or opt == "choose":
                continue
            if len(norm_part) <= 2 and norm_part.isdigit():
                # Match standalone number or ordinal like "4", "4th", "sem 4", "4th semester"
                if re.search(rf"\b{re.escape(norm_part)}(?:st|nd|rd|th)?\b", opt):
                    score = 0.9
                else:
                    score = 0.0
            elif norm_part in opt or opt in norm_part:
                score = 0.85 + 0.1 * (min(len(norm_part), len(opt)) / max(len(norm_part), len(opt), 1))
            else:
                score = SequenceMatcher(None, norm_part, opt).ratio()
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx is not None and best_score >= 0.68 and best_idx not in matched_indices:
            matched_indices.append(best_idx)

    return matched_indices


class GoogleFormAutomator:
    """Runs Playwright Chromium (non-headless) in a dedicated thread so review sessions persist."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event: threading.Event | None = None
        self._worker_thread: threading.Thread | None = None
        self._cmd_queue: queue.Queue[tuple[str, queue.Queue[dict[str, Any]]]] | None = None
        self._browser_open = False
        self._can_submit = False

    @property
    def is_browser_open(self) -> bool:
        return self._browser_open

    @property
    def can_submit(self) -> bool:
        return self._browser_open and self._can_submit

    def close_active_session(self) -> bool:
        """Signal any open review browser session to close and wait briefly."""
        with self._lock:
            thread = self._worker_thread
            stop_event = self._stop_event

        if stop_event is not None:
            stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=6.0)
        return not self._browser_open

    def submit_active_form(self) -> dict[str, Any]:
        """Submit the currently open form paused for review in Chromium."""
        with self._lock:
            cmd_queue = self._cmd_queue
            is_open = self._browser_open

        if not is_open or cmd_queue is None:
            return {
                "status": "error",
                "message": "No active Chromium form session is open.",
                "browser_open": False,
                "can_submit": False,
            }

        reply_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        cmd_queue.put(("submit", reply_queue))
        try:
            return reply_queue.get(timeout=15.0)
        except queue.Empty:
            return {
                "status": "error",
                "message": "Timed out waiting for Chromium to submit the form.",
                "browser_open": self._browser_open,
                "can_submit": self.can_submit,
            }

    def run_autofill(self, url: str, profile: dict[str, Any], auto_submit: bool = False) -> AutofillReport:
        """Launch Chromium locally, or run Cloud Pre-Fill fallback in serverless environments."""
        self.close_active_session()

        if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME") or not HAS_PLAYWRIGHT or sync_playwright is None:
            return self._run_http_cloud_autofill(url, profile, auto_submit)

        result_queue: queue.Queue[AutofillReport] = queue.Queue(maxsize=1)
        stop_event = threading.Event()
        cmd_queue: queue.Queue[tuple[str, queue.Queue[dict[str, Any]]]] = queue.Queue()

        thread = threading.Thread(
            target=self._execute_in_thread,
            args=(url, profile, auto_submit, stop_event, cmd_queue, result_queue),
            daemon=True,
        )

        with self._lock:
            self._stop_event = stop_event
            self._worker_thread = thread
            self._cmd_queue = cmd_queue

        thread.start()
        report = result_queue.get()

        # If Playwright Chromium isn't installed in this environment, fall back to Cloud Pre-Fill
        if report.status == "error" and (
            "Executable doesn't exist" in report.message or "Missing X server" in report.message
        ):
            return self._run_http_cloud_autofill(url, profile, auto_submit)
        return report

    def _run_http_cloud_autofill(
        self, url: str, profile: dict[str, Any], auto_submit: bool = False
    ) -> AutofillReport:
        """Serverless-friendly Google Form parser + matcher generating a pre-filled URL or HTTP submit."""
        entries = build_profile_entries(profile)
        vector_store.sync_profile(entries)
        field_logs: list[FieldLog] = []

        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                    )
                },
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                final_url = resp.geturl()
                html = resp.read().decode("utf-8", errors="replace")
        except Exception as exc:
            return self._build_report(
                status="error",
                message=f"Could not fetch Google Form: {exc}",
                url=url,
                auto_submit=auto_submit,
                pages_processed=0,
                field_logs=field_logs,
                browser_open=False,
                mode="cloud_prefill",
            )

        if self._is_google_login(final_url):
            return self._build_report(
                status="needs_login",
                message=(
                    "This Google Form requires Google Sign-In. Open it directly in your browser or run "
                    "FormPilot locally with Playwright Chromium to sign in visually."
                ),
                url=final_url,
                auto_submit=auto_submit,
                pages_processed=0,
                field_logs=field_logs,
                browser_open=False,
                mode="cloud_prefill",
                prefill_url=final_url,
            )

        marker = "FB_PUBLIC_LOAD_DATA_"
        marker_idx = html.find(marker)
        if marker_idx == -1:
            return self._build_report(
                status="error",
                message="Could not parse Google Form questions from the page. Make sure the link is a valid public Google Form.",
                url=final_url,
                auto_submit=auto_submit,
                pages_processed=0,
                field_logs=field_logs,
                browser_open=False,
                mode="cloud_prefill",
            )

        try:
            arr_start = html.index("[", marker_idx)
            form_data, _ = json.JSONDecoder().raw_decode(html[arr_start:])
        except Exception as exc:
            return self._build_report(
                status="error",
                message=f"Failed to decode Google Form schema: {exc}",
                url=final_url,
                auto_submit=auto_submit,
                pages_processed=0,
                field_logs=field_logs,
                browser_open=False,
                mode="cloud_prefill",
            )

        raw_items = (
            form_data[1][1]
            if isinstance(form_data, list)
            and len(form_data) > 1
            and isinstance(form_data[1], list)
            and len(form_data[1]) > 1
            and isinstance(form_data[1][1], list)
            else []
        )

        type_map = {
            0: "text",
            1: "textarea",
            2: "radio",
            3: "dropdown",
            4: "checkbox",
            5: "radio",
            9: "date",
            10: "time",
        }

        page_num = 1
        query_params: list[tuple[str, str]] = []
        missing_required: list[str] = []

        for item in raw_items:
            if not isinstance(item, list) or len(item) < 4:
                continue
            q_type = item[3]
            if q_type == 8:
                page_num += 1
                continue

            title = str(item[1] or "").strip()
            if not title:
                continue

            slots = item[4] if len(item) > 4 and isinstance(item[4], list) else []
            if not slots or not isinstance(slots[0], list):
                continue

            slot = slots[0]
            entry_id = slot[0]
            raw_opts = slot[1] if len(slot) > 1 and isinstance(slot[1], list) else []
            is_required = bool(slot[2]) if len(slot) > 2 else False
            input_type = type_map.get(q_type, "unknown")
            option_labels = [
                str(opt[0]).strip()
                for opt in raw_opts
                if isinstance(opt, list) and len(opt) > 0 and opt[0] is not None and str(opt[0]).strip()
            ]

            matched_key, matched_value, score, match_method = hybrid_match_question(title, entries)
            log = FieldLog(
                page=page_num,
                question=title,
                required=is_required,
                input_type=input_type,
                matched_key=matched_key,
                match_method=match_method,
                confidence=score,
            )

            if not matched_value or input_type == "unknown":
                log.status = "unmatched"
                log.note = "No matching profile field found" if not matched_value else "Unsupported input type"
                if is_required:
                    missing_required.append(title)
                field_logs.append(log)
                continue

            if input_type in {"radio", "dropdown"} and option_labels:
                indices = find_best_option_indices(matched_value, option_labels, multi=False)
                if indices:
                    chosen = option_labels[indices[0]]
                    log.status = "filled"
                    log.filled_value = chosen
                    log.note = f"Matched option '{chosen}'"
                    query_params.append((f"entry.{entry_id}", chosen))
                else:
                    log.status = "failed"
                    log.note = f"No option matched '{matched_value}'"
                    if is_required:
                        missing_required.append(title)
            elif input_type == "checkbox" and option_labels:
                indices = find_best_option_indices(matched_value, option_labels, multi=True)
                if indices:
                    chosen_list = [option_labels[i] for i in indices]
                    log.status = "filled"
                    log.filled_value = ", ".join(chosen_list)
                    log.note = f"Checked {log.filled_value}"
                    for chosen in chosen_list:
                        query_params.append((f"entry.{entry_id}", chosen))
                else:
                    log.status = "failed"
                    log.note = f"No checkbox option matched '{matched_value}'"
                    if is_required:
                        missing_required.append(title)
            else:
                log.status = "filled"
                log.filled_value = matched_value
                query_params.append((f"entry.{entry_id}", matched_value))

            field_logs.append(log)

        base_form_url = final_url.split("?")[0]
        if base_form_url.endswith("/formResponse"):
            base_form_url = base_form_url[: -len("/formResponse")] + "/viewform"

        prefill_qs = urllib.parse.urlencode([("usp", "pp_url"), *query_params])
        prefill_url = f"{base_form_url}?{prefill_qs}" if query_params else base_form_url

        if auto_submit and not missing_required and query_params:
            submit_url = base_form_url.replace("/viewform", "/formResponse")
            post_pairs = list(query_params)
            if page_num > 1:
                post_pairs.append(("pageHistory", ",".join(str(i) for i in range(page_num))))
            try:
                post_req = urllib.request.Request(
                    submit_url,
                    data=urllib.parse.urlencode(post_pairs).encode("utf-8"),
                    headers={
                        "Content-Type": "application/x-www-form-urlencoded",
                        "User-Agent": "Mozilla/5.0",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(post_req, timeout=20) as resp:
                    resp_body = resp.read().decode("utf-8", errors="replace").lower()
                    if "your response has been recorded" in resp_body or "formresponse" in resp.geturl().lower():
                        return self._build_report(
                            status="submitted",
                            message="Form submitted automatically via Cloud Mode! Response recorded.",
                            url=final_url,
                            auto_submit=auto_submit,
                            pages_processed=page_num,
                            field_logs=field_logs,
                            browser_open=False,
                            mode="cloud_prefill",
                            prefill_url=prefill_url,
                        )
            except Exception:
                pass

        filled_count = sum(1 for f in field_logs if f.status == "filled")
        if missing_required:
            status = "incomplete_required"
            msg = (
                f"Prepared pre-filled Google Form ({filled_count} field(s) matched across {page_num} page(s)). "
                f"Required field(s) need your input: {', '.join(missing_required[:3])}. "
                "Click 'Open Pre-Filled Form' to review and submit."
            )
        else:
            status = "paused_for_review"
            msg = (
                f"Prepared pre-filled Google Form ({filled_count} field(s) matched across {page_num} page(s)). "
                "Click 'Open Pre-Filled Form' to open it in your browser with answers filled in."
            )

        return self._build_report(
            status=status,
            message=msg,
            url=final_url,
            auto_submit=auto_submit,
            pages_processed=page_num,
            field_logs=field_logs,
            browser_open=False,
            mode="cloud_prefill",
            prefill_url=prefill_url,
        )

    def _execute_in_thread(
        self,
        url: str,
        profile: dict[str, Any],
        auto_submit: bool,
        stop_event: threading.Event,
        cmd_queue: queue.Queue[tuple[str, queue.Queue[dict[str, Any]]]],
        result_queue: queue.Queue[AutofillReport],
    ) -> None:
        BROWSER_DATA_DIR.mkdir(parents=True, exist_ok=True)
        entries = build_profile_entries(profile)
        vector_store.sync_profile(entries)
        field_logs: list[FieldLog] = []
        pages_processed = 0
        report_sent = False

        try:
            with sync_playwright() as p:
                context = p.chromium.launch_persistent_context(
                    user_data_dir=str(BROWSER_DATA_DIR),
                    headless=False,
                    args=["--start-maximized"],
                    no_viewport=True,
                )
                self._browser_open = True
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=30000)

                # If Google requires authentication, give the user time to sign in manually
                if self._is_google_login(page.url):
                    logged_in = self._wait_for_login(page, stop_event, timeout_seconds=120)
                    if not logged_in:
                        report = self._build_report(
                            status="needs_login",
                            message=(
                                "Google Sign-In is required for this form. Please complete login in the "
                                "opened Chromium window, then re-run Auto-Fill (your session will be remembered)."
                            ),
                            url=page.url,
                            auto_submit=auto_submit,
                            pages_processed=0,
                            field_logs=field_logs,
                            browser_open=True,
                        )
                        result_queue.put(report)
                        report_sent = True
                        self._keep_alive_until_closed(context, page, stop_event, cmd_queue)
                        return

                # Wait for form items to render
                try:
                    page.locator('div[role="listitem"]').first.wait_for(state="visible", timeout=15000)
                except PlaywrightTimeoutError:
                    report = self._build_report(
                        status="error",
                        message="Could not find any Google Form questions on this page. Check the URL or form permissions.",
                        url=page.url,
                        auto_submit=auto_submit,
                        pages_processed=0,
                        field_logs=field_logs,
                        browser_open=True,
                    )
                    result_queue.put(report)
                    report_sent = True
                    self._keep_alive_until_closed(context, page, stop_event, cmd_queue)
                    return

                final_status = "paused_for_review"
                final_message = "Form filled! Review your answers in the Chromium window and click Submit when ready."

                max_pages = 20
                while pages_processed < max_pages:
                    pages_processed += 1
                    page_logs, missing_required = self._process_current_page(page, pages_processed, entries)
                    field_logs.extend(page_logs)

                    next_btn = self._find_nav_button(page, ["next"])
                    submit_btn = self._find_nav_button(page, ["submit"])

                    if next_btn is not None:
                        if missing_required:
                            final_status = "incomplete_required"
                            missing_list = ", ".join(missing_required[:4])
                            final_message = (
                                f"Stopped on page {pages_processed}: required question(s) need your input "
                                f"({missing_list}). Fill them in Chromium and click Next."
                            )
                            break

                        prev_signature = self._page_question_signature(page)
                        next_btn.scroll_into_view_if_needed()
                        next_btn.click()
                        page.wait_for_timeout(1200)

                        # Check if Google Forms blocked advancement due to validation errors
                        if self._has_validation_error(page) or self._page_question_signature(page) == prev_signature:
                            final_status = "incomplete_required"
                            final_message = (
                                f"Stopped on page {pages_processed}: Google Forms flagged a required or invalid field. "
                                "Please review it in the Chromium window."
                            )
                            break
                        continue

                    if submit_btn is not None:
                        if auto_submit:
                            if missing_required:
                                final_status = "incomplete_required"
                                missing_list = ", ".join(missing_required[:4])
                                final_message = (
                                    f"Paused before Submit on page {pages_processed}: required question(s) "
                                    f"missing ({missing_list}). Complete them in Chromium to submit."
                                )
                                break

                            submit_btn.scroll_into_view_if_needed()
                            submit_btn.click()
                            page.wait_for_timeout(2000)

                            if self._is_submitted(page):
                                final_status = "submitted"
                                final_message = "Form auto-submitted successfully! Confirmation is visible in Chromium."
                            elif self._has_validation_error(page):
                                final_status = "incomplete_required"
                                final_message = (
                                    "Auto-Submit paused: Google Forms reported a validation error. "
                                    "Please check the highlighted field in Chromium."
                                )
                            else:
                                final_status = "submitted"
                                final_message = "Clicked Submit. Please verify the confirmation page in Chromium."
                        else:
                            final_status = "paused_for_review"
                            final_message = (
                                f"Filled {sum(1 for f in field_logs if f.status == 'filled')} field(s) across "
                                f"{pages_processed} page(s). Paused on the final page for your review before submitting."
                            )
                        break

                    # Neither Next nor Submit found
                    final_status = "paused_for_review"
                    final_message = "Finished scanning visible questions. Review the browser window."
                    break

                self._can_submit = final_status in {"paused_for_review", "incomplete_required"}

                report = self._build_report(
                    status=final_status,
                    message=final_message,
                    url=page.url,
                    auto_submit=auto_submit,
                    pages_processed=pages_processed,
                    field_logs=field_logs,
                    browser_open=True,
                )
                result_queue.put(report)
                report_sent = True

                # Keep the visible Chromium window open so the user can review / login / submit
                self._keep_alive_until_closed(context, page, stop_event, cmd_queue)

        except Exception as exc:
            if not report_sent:
                result_queue.put(
                    self._build_report(
                        status="error",
                        message=f"Automation failed: {exc}",
                        url=url,
                        auto_submit=auto_submit,
                        pages_processed=pages_processed,
                        field_logs=field_logs,
                        browser_open=False,
                    )
                )
        finally:
            self._browser_open = False
            self._can_submit = False

    def _submit_on_page(self, page: Page) -> dict[str, Any]:
        """Attempt to click Submit on the active Google Form page."""
        try:
            if self._is_submitted(page):
                self._can_submit = False
                return {
                    "status": "submitted",
                    "message": "Form is already submitted! Confirmation is visible in Chromium.",
                    "browser_open": True,
                    "can_submit": False,
                }

            submit_btn = self._find_nav_button(page, ["submit"])
            if submit_btn is None:
                return {
                    "status": "incomplete_required",
                    "message": "Submit button is not visible on the current page. Click 'Next' in Chromium until the final page, then try again.",
                    "browser_open": True,
                    "can_submit": True,
                }

            submit_btn.scroll_into_view_if_needed()
            submit_btn.click()
            page.wait_for_timeout(2000)

            if self._is_submitted(page):
                self._can_submit = False
                return {
                    "status": "submitted",
                    "message": "Form submitted successfully! Confirmation is visible in Chromium.",
                    "browser_open": True,
                    "can_submit": False,
                }

            if self._has_validation_error(page):
                return {
                    "status": "incomplete_required",
                    "message": "Google Forms reported a missing or invalid required field. Complete it in Chromium and click Submit again.",
                    "browser_open": True,
                    "can_submit": True,
                }

            self._can_submit = False
            return {
                "status": "submitted",
                "message": "Clicked Submit. Please verify the confirmation page in Chromium.",
                "browser_open": True,
                "can_submit": False,
            }
        except Exception as exc:
            return {
                "status": "error",
                "message": f"Failed to submit form: {exc}",
                "browser_open": self._browser_open,
                "can_submit": self.can_submit,
            }

    def _keep_alive_until_closed(
        self,
        context: Any,
        page: Page,
        stop_event: threading.Event,
        cmd_queue: queue.Queue[tuple[str, queue.Queue[dict[str, Any]]]],
    ) -> None:
        try:
            while not stop_event.is_set():
                if not context.pages:
                    break
                try:
                    while True:
                        cmd, reply_q = cmd_queue.get_nowait()
                        if cmd == "submit":
                            active_page = context.pages[-1] if context.pages else page
                            reply_q.put(self._submit_on_page(active_page))
                except queue.Empty:
                    pass
                try:
                    context.pages[0].wait_for_timeout(250)
                except Exception:
                    break
        finally:
            try:
                context.close()
            except Exception:
                pass
            self._browser_open = False
            self._can_submit = False

    @staticmethod
    def _is_google_login(current_url: str) -> bool:
        return "accounts.google.com" in current_url.lower()

    def _wait_for_login(self, page: Page, stop_event: threading.Event, timeout_seconds: int = 120) -> bool:
        elapsed = 0.0
        while elapsed < timeout_seconds and not stop_event.is_set():
            if not self._is_google_login(page.url):
                return True
            page.wait_for_timeout(1000)
            elapsed += 1.0
        return not self._is_google_login(page.url)

    @staticmethod
    def _page_question_signature(page: Page) -> list[str]:
        headings = page.locator('div[role="listitem"] [role="heading"]')
        count = headings.count()
        return [headings.nth(i).inner_text().strip() for i in range(count)]

    @staticmethod
    def _has_validation_error(page: Page) -> bool:
        alerts = page.locator('div[role="listitem"] [role="alert"]')
        for i in range(alerts.count()):
            text = alerts.nth(i).inner_text().strip()
            if text:
                return True
        return False

    @staticmethod
    def _is_submitted(page: Page) -> bool:
        if "formresponse" in page.url.lower():
            return True
        body_text = page.locator("body").inner_text().lower()
        return (
            "your response has been recorded" in body_text
            or "submit another response" in body_text
        )

    @staticmethod
    def _find_nav_button(page: Page, labels: list[str]) -> Locator | None:
        buttons = page.locator('div[role="button"]')
        target_set = {lbl.lower() for lbl in labels}
        for i in range(buttons.count()):
            btn = buttons.nth(i)
            try:
                if not btn.is_visible():
                    continue
                txt = btn.inner_text().strip().lower()
                if txt in target_set:
                    return btn
            except Exception:
                continue
        return None

    def _process_current_page(
        self, page: Page, page_num: int, entries: list[dict[str, Any]]
    ) -> tuple[list[FieldLog], list[str]]:
        logs: list[FieldLog] = []
        missing_required: list[str] = []

        items = page.locator('div[role="listitem"]')
        count = items.count()

        for idx in range(count):
            item = items.nth(idx)
            heading = item.locator('[role="heading"]').first
            if heading.count() == 0:
                continue

            raw_title = heading.inner_text().strip()
            if not raw_title:
                continue

            is_required = "*" in raw_title or item.locator('[aria-label="Required question"]').count() > 0
            clean_title = raw_title.replace("*", "").strip()
            input_type = self._detect_input_type(item)

            matched_key, matched_value, score, match_method = hybrid_match_question(clean_title, entries)
            log = FieldLog(
                page=page_num,
                question=clean_title,
                required=is_required,
                input_type=input_type,
                matched_key=matched_key,
                match_method=match_method,
                confidence=score,
            )

            if not matched_value or input_type == "unknown":
                if self._is_item_filled(item, input_type):
                    log.status = "already_filled"
                    log.note = "Already populated on form"
                else:
                    log.status = "unmatched"
                    log.note = "No matching profile field found" if not matched_value else "Unsupported input type"
                    if is_required:
                        missing_required.append(clean_title)
                logs.append(log)
                continue

            filled, note = self._fill_item(page, item, input_type, matched_value)
            if filled:
                log.status = "filled"
                log.filled_value = matched_value
                log.note = note
            else:
                log.status = "failed"
                log.note = note or "Could not match/fill value"
                if is_required and not self._is_item_filled(item, input_type):
                    missing_required.append(clean_title)
            logs.append(log)

        return logs, missing_required

    @staticmethod
    def _detect_input_type(item: Locator) -> str:
        if item.locator("textarea").count() > 0:
            return "textarea"
        if item.locator('[role="radiogroup"]').count() > 0 or item.locator('[role="radio"]').count() > 0:
            return "radio"
        if item.locator('[role="checkbox"]').count() > 0:
            return "checkbox"
        if item.locator('[role="listbox"]').count() > 0:
            return "dropdown"
        if item.locator('input[type="date"]').count() > 0:
            return "date"
        if item.locator('input[type="time"]').count() > 0:
            return "time"
        if item.locator('input:not([type="hidden"]):not([type="radio"]):not([type="checkbox"])').count() > 0:
            return "text"
        return "unknown"

    @staticmethod
    def _is_item_filled(item: Locator, input_type: str) -> bool:
        try:
            if input_type in {"text", "date", "time"}:
                inp = item.locator('input:not([type="hidden"]):not([type="radio"]):not([type="checkbox"])').first
                return bool(inp.input_value().strip())
            if input_type == "textarea":
                return bool(item.locator("textarea").first.input_value().strip())
            if input_type == "radio":
                radios = item.locator('[role="radio"][aria-checked="true"]')
                return radios.count() > 0
            if input_type == "checkbox":
                checks = item.locator('[role="checkbox"][aria-checked="true"]')
                return checks.count() > 0
            if input_type == "dropdown":
                selected = item.locator('[role="listbox"] [role="option"][aria-selected="true"]')
                if selected.count() > 0:
                    val = selected.first.get_attribute("data-value") or selected.first.inner_text().strip()
                    return bool(val and val.lower() != "choose")
        except Exception:
            pass
        return False

    def _fill_item(
        self, page: Page, item: Locator, input_type: str, value: str
    ) -> tuple[bool, str]:
        try:
            item.scroll_into_view_if_needed()

            if input_type in {"text", "date", "time"}:
                inp = item.locator('input:not([type="hidden"]):not([type="radio"]):not([type="checkbox"])').first
                inp.click()
                inp.fill(value)
                return True, ""

            if input_type == "textarea":
                ta = item.locator("textarea").first
                ta.click()
                ta.fill(value)
                return True, ""

            if input_type == "radio":
                radios = item.locator('[role="radio"]')
                option_labels = [
                    (radios.nth(i).get_attribute("data-value") or radios.nth(i).inner_text()).strip()
                    for i in range(radios.count())
                ]
                indices = find_best_option_indices(value, option_labels, multi=False)
                if indices:
                    radios.nth(indices[0]).click()
                    return True, f"Selected '{option_labels[indices[0]]}'"
                return False, f"No radio option matched '{value}'"

            if input_type == "checkbox":
                checks = item.locator('[role="checkbox"]')
                option_labels = [
                    (checks.nth(i).get_attribute("data-answer-value") or checks.nth(i).inner_text()).strip()
                    for i in range(checks.count())
                ]
                indices = find_best_option_indices(value, option_labels, multi=True)
                if indices:
                    selected_names = []
                    for idx in indices:
                        chk = checks.nth(idx)
                        if chk.get_attribute("aria-checked") != "true":
                            chk.click()
                        selected_names.append(option_labels[idx])
                    return True, f"Checked {', '.join(selected_names)}"
                return False, f"No checkbox option matched '{value}'"

            if input_type == "dropdown":
                listbox = item.locator('[role="listbox"]').first
                listbox.click()
                page.wait_for_timeout(350)

                # Google Forms renders open dropdown options inside an overlay popup or inside the listbox
                popup_options = item.locator('div[role="listbox"] [role="option"]:visible')
                if popup_options.count() <= 1:
                    popup_options = page.locator('[role="option"]:visible')

                option_labels = []
                for i in range(popup_options.count()):
                    opt = popup_options.nth(i)
                    lbl = (opt.get_attribute("data-value") or opt.inner_text()).strip()
                    option_labels.append(lbl)

                indices = find_best_option_indices(value, option_labels, multi=False)
                if indices:
                    target_opt = popup_options.nth(indices[0])
                    target_opt.scroll_into_view_if_needed()
                    target_opt.click()
                    page.wait_for_timeout(250)
                    return True, f"Selected '{option_labels[indices[0]]}'"

                # Close dropdown cleanly if nothing matched
                page.keyboard.press("Escape")
                return False, f"No dropdown option matched '{value}'"

            return False, f"Unsupported input type: {input_type}"
        except Exception as exc:
            return False, str(exc)

    @staticmethod
    def _build_report(
        status: str,
        message: str,
        url: str,
        auto_submit: bool,
        pages_processed: int,
        field_logs: list[FieldLog],
        browser_open: bool,
        mode: str = "playwright",
        prefill_url: str = "",
    ) -> AutofillReport:
        filled_count = sum(1 for f in field_logs if f.status == "filled")
        unmatched_count = sum(1 for f in field_logs if f.status in {"unmatched", "failed"})
        return AutofillReport(
            status=status,
            message=message,
            url=url,
            auto_submit=auto_submit,
            pages_processed=pages_processed,
            total_fields=len(field_logs),
            filled_count=filled_count,
            unmatched_count=unmatched_count,
            browser_open=browser_open,
            mode=mode,
            prefill_url=prefill_url,
            fields=[asdict(f) for f in field_logs],
        )


automator = GoogleFormAutomator()
