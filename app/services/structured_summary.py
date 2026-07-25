from __future__ import annotations

import json
import re
from typing import Any

from app.schemas import ProcessingProfile, SummarySection

PROFILE_SECTION_SPECS: dict[ProcessingProfile, list[tuple[str, str, str]]] = {
    ProcessingProfile.research_paper: [
        ("research_question", "Research question", "Câu hỏi nghiên cứu"),
        ("method", "Method", "Phương pháp"),
        ("findings", "Key findings", "Phát hiện chính"),
        ("notable_figures", "Notable figures", "Số liệu đáng chú ý"),
    ],
    ProcessingProfile.textbook: [
        ("core_concepts", "Core concepts", "Khái niệm cốt lõi"),
        ("definitions", "Short definitions", "Định nghĩa ngắn"),
        ("review_notes", "Review notes", "Ý ôn tập"),
    ],
    ProcessingProfile.meeting_notes: [
        ("decisions", "Decisions", "Quyết định"),
        ("action_items", "Action items", "Việc cần làm"),
        ("notes", "Additional notes", "Ghi chú thêm"),
    ],
}


def section_ids_for_profile(profile: ProcessingProfile) -> list[str]:
    return [item[0] for item in PROFILE_SECTION_SPECS[profile]]


def default_label_for(profile: ProcessingProfile, section_id: str, *, vietnamese: bool) -> str:
    for item_id, en_label, vi_label in PROFILE_SECTION_SPECS[profile]:
        if item_id == section_id:
            return vi_label if vietnamese else en_label
    return section_id


def structured_output_instruction(profile: ProcessingProfile) -> str:
    specs = PROFILE_SECTION_SPECS[profile]
    id_list = ", ".join(item[0] for item in specs)
    label_hints = "; ".join(f"{item[0]} → EN “{item[1]}” / VI “{item[2]}”" for item in specs)
    return (
        "Return ONLY valid JSON (no markdown fences, no commentary) with this exact shape:\n"
        '{"sections":[{"id":"string","label":"string","body":"string"}]}\n'
        f"Use these section ids in order when content exists: {id_list}.\n"
        f"Label language hints: {label_hints}. "
        "Write label and body in the same language as the source/summary content. "
        "Omit a section only when the source truly has no information for it. "
        "Do not invent facts. Put concrete details inside body fields."
    )


def join_sections_to_summary(sections: list[SummarySection]) -> str:
    parts: list[str] = []
    for section in sections:
        body = section.body.strip()
        if not body:
            continue
        label = section.label.strip() or section.id
        parts.append(f"{label}\n{body}")
    return "\n\n".join(parts)


def looks_like_json_leak(text: str) -> bool:
    """True when model output is JSON/fenced JSON that must not be shown as summary."""
    cleaned = text.strip()
    if not cleaned:
        return False
    if cleaned.startswith("```"):
        return True
    if cleaned.startswith("{") and (
        '"sections"' in cleaned or "'sections'" in cleaned or cleaned.startswith('{"sections"')
    ):
        return True
    return False


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        decoded = json.loads(text)
        if isinstance(decoded, dict):
            return decoded
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            decoded = json.loads(text[start : end + 1])
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            return None

    return None


def parse_structured_response(
    raw: str,
    profile: ProcessingProfile,
) -> tuple[str, list[SummarySection]]:
    """Parse model JSON into (summary, sections). Never returns raw JSON as summary."""
    payload = _extract_json_object(raw)
    if payload is None:
        if looks_like_json_leak(raw):
            return "", []
        return raw.strip(), []

    raw_sections = payload.get("sections")
    if not isinstance(raw_sections, list):
        summary = payload.get("summary")
        if isinstance(summary, str) and summary.strip() and not looks_like_json_leak(summary):
            return summary.strip(), []
        return "", []

    allowed = section_ids_for_profile(profile)
    allowed_set = set(allowed)
    by_id: dict[str, SummarySection] = {}

    for item in raw_sections:
        if not isinstance(item, dict):
            continue
        section_id = str(item.get("id") or "").strip()
        if section_id not in allowed_set:
            continue
        label = str(item.get("label") or "").strip()
        body = str(item.get("body") or "").strip()
        if not body:
            continue
        if not label:
            label = default_label_for(profile, section_id, vietnamese=True)
        by_id[section_id] = SummarySection(id=section_id, label=label, body=body)

    sections = [by_id[section_id] for section_id in allowed if section_id in by_id]
    if not sections:
        summary = payload.get("summary")
        if isinstance(summary, str) and summary.strip() and not looks_like_json_leak(summary):
            return summary.strip(), []
        # Empty sections JSON (common on very short input) — do not leak raw JSON.
        return "", []

    summary = join_sections_to_summary(sections)
    return summary, sections
