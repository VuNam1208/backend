from app.schemas import ProcessingProfile
from app.services.structured_summary import (
    join_sections_to_summary,
    parse_structured_response,
)
from app.schemas import SummarySection


def test_parse_structured_json_research():
    raw = """
    {
      "sections": [
        {"id": "research_question", "label": "Câu hỏi nghiên cứu", "body": "AI có rút ngắn thời gian đọc?"},
        {"id": "method", "label": "Phương pháp", "body": "Nghiên cứu hỗn hợp với 48 người."},
        {"id": "findings", "label": "Phát hiện chính", "body": "Tóm tắt có cấu trúc giúp nhanh hơn."},
        {"id": "notable_figures", "label": "Số liệu đáng chú ý", "body": "Thời gian đọc giảm rõ."}
      ]
    }
    """
    summary, sections = parse_structured_response(raw, ProcessingProfile.research_paper)
    assert len(sections) == 4
    assert sections[0].id == "research_question"
    assert "Câu hỏi nghiên cứu" in summary
    assert "AI có rút ngắn" in summary


def test_parse_fenced_json_meeting():
    raw = """```json
{"sections":[
  {"id":"decisions","label":"Quyết định","body":"Giữ offline-first."},
  {"id":"action_items","label":"Việc cần làm","body":"• Hài — StoreKit"},
  {"id":"notes","label":"Ghi chú thêm","body":"Không nhồi stats."}
]}
```"""
    summary, sections = parse_structured_response(raw, ProcessingProfile.meeting_notes)
    assert [s.id for s in sections] == ["decisions", "action_items", "notes"]
    assert summary.startswith("Quyết định")


def test_parse_plain_text_fallback():
    raw = "Đây chỉ là tóm tắt phẳng không JSON."
    summary, sections = parse_structured_response(raw, ProcessingProfile.textbook)
    assert sections == []
    assert summary == raw


def test_parse_empty_sections_does_not_leak_json():
    raw = '```json\n{"sections":[]}\n```'
    summary, sections = parse_structured_response(raw, ProcessingProfile.research_paper)
    assert summary == ""
    assert sections == []


def test_parse_empty_sections_object_does_not_leak_json():
    raw = '{"sections":[]}'
    summary, sections = parse_structured_response(raw, ProcessingProfile.textbook)
    assert summary == ""
    assert sections == []


def test_looks_like_json_leak():
    from app.services.structured_summary import looks_like_json_leak

    assert looks_like_json_leak('```json\n{"sections":[]}\n```')
    assert looks_like_json_leak('{"sections":[]}')
    assert not looks_like_json_leak("hạy Prompt Dart")


def test_join_sections():
    text = join_sections_to_summary(
        [
            SummarySection(id="a", label="A", body="một"),
            SummarySection(id="b", label="B", body=""),
            SummarySection(id="c", label="C", body="ba"),
        ]
    )
    assert text == "A\nmột\n\nC\nba"

