from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from app.config import Settings
from app.schemas import (
    ProcessingProfile,
    SummarizeRequest,
    SummarizeResponse,
    SummaryLanguage,
    SummaryQuality,
    SummarySection,
)
from app.services.ai_gateway import (
    AIGateway,
    CompletionRequest,
    ProviderError,
)
from app.services.structured_summary import (
    looks_like_json_leak,
    parse_structured_response,
    structured_output_instruction,
)

MIN_FINAL_TARGET_COVERAGE = 0.98
MAX_FINAL_TARGET_OVERAGE = 1.1
OUTPUT_TOKEN_TO_WORD_RATIO = 2.2
# Below this, skip JSON sections — short inputs often return {"sections":[]}.
MIN_WORDS_FOR_STRUCTURED_OUTPUT = 40
logger = logging.getLogger("text_summarizer.summarizer")


@dataclass(frozen=True)
class SummarizerError(Exception):
    message: str
    status_code: int = 500


class AISummarizer:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._gateway = AIGateway(settings)
        self._last_model_label: str | None = None

    async def summarize(self, request: SummarizeRequest) -> SummarizeResponse:
        try:
            provider = self._gateway.active_provider
        except ProviderError as error:
            raise SummarizerError(error.message, error.status_code) from error

        text = request.text.strip()
        original_word_count = count_words(text)
        final_target_words = target_word_count(
            original_word_count,
            request.targetRatio,
        )
        chunks = split_into_chunks(text, self._settings.chunk_chars)
        is_chunked = len(chunks) > 1
        use_sectioned_output = should_use_sectioned_output(
            is_chunked=is_chunked,
            target_words=final_target_words,
            max_output_tokens=self._settings.ai_max_output_tokens,
        )
        prefer_plain_output = original_word_count < MIN_WORDS_FOR_STRUCTURED_OUTPUT
        chunk_target_ratio = chunk_note_ratio(request.targetRatio)
        self._last_model_label = self._gateway.resolve_model_label(request.quality)

        logger.info(
            "Summarizing document: profile=%s original_words=%s target_ratio=%.2f target_words=%s chunks=%s sectioned=%s plain=%s quality=%s",
            request.processingProfile.value,
            original_word_count,
            request.targetRatio,
            final_target_words,
            len(chunks),
            use_sectioned_output,
            prefer_plain_output,
            request.quality.value,
        )

        async def summarize_chunk(chunk: str) -> str:
            chunk_word_count = count_words(chunk)
            if use_sectioned_output:
                call_ratio = request.targetRatio
                call_target_words = target_word_count(
                    chunk_word_count,
                    request.targetRatio,
                )
                call_mode = "section"
            elif is_chunked:
                call_ratio = chunk_target_ratio
                call_target_words = target_word_count(
                    chunk_word_count,
                    chunk_target_ratio,
                )
                call_mode = "chunk"
            elif prefer_plain_output:
                call_ratio = request.targetRatio
                call_target_words = final_target_words
                call_mode = "final_plain"
            else:
                call_ratio = request.targetRatio
                call_target_words = final_target_words
                call_mode = "final"

            call_original_word_count = chunk_word_count if is_chunked else original_word_count
            section_summary = await self._call_provider(
                text=chunk,
                target_ratio=call_ratio,
                target_words=call_target_words,
                original_word_count=call_original_word_count,
                language=request.language,
                quality=request.quality,
                processing_profile=request.processingProfile,
                mode=call_mode,
            )
            return section_summary

        partial_summaries = await asyncio.gather(
            *(summarize_chunk(chunk) for chunk in chunks)
        )

        sections: list[SummarySection] = []
        if use_sectioned_output:
            joined = join_section_summaries(partial_summaries)
            if prefer_plain_output:
                summary = joined
            else:
                structured_raw = await self._call_provider(
                    text=joined,
                    target_ratio=request.targetRatio,
                    target_words=final_target_words,
                    original_word_count=original_word_count,
                    language=request.language,
                    quality=request.quality,
                    processing_profile=request.processingProfile,
                    mode="structure",
                )
                summary, sections = parse_structured_response(
                    structured_raw,
                    request.processingProfile,
                )
                if not summary.strip() or looks_like_json_leak(summary):
                    summary = joined
                    sections = []
        elif len(partial_summaries) == 1:
            raw = partial_summaries[0]
            if prefer_plain_output:
                summary = raw.strip()
                sections = []
            else:
                summary, sections = parse_structured_response(
                    raw,
                    request.processingProfile,
                )
                if not summary.strip() or looks_like_json_leak(summary):
                    summary = await self._call_provider(
                        text=request.text.strip(),
                        target_ratio=request.targetRatio,
                        target_words=final_target_words,
                        original_word_count=original_word_count,
                        language=request.language,
                        quality=request.quality,
                        processing_profile=request.processingProfile,
                        mode="final_plain",
                    )
                    sections = []
        else:
            merge_mode = "final_plain" if prefer_plain_output else "final"
            merged_raw = await self._call_provider(
                text="\n\n".join(partial_summaries),
                target_ratio=request.targetRatio,
                target_words=final_target_words,
                original_word_count=original_word_count,
                language=request.language,
                quality=request.quality,
                processing_profile=request.processingProfile,
                mode=merge_mode,
            )
            if prefer_plain_output:
                summary = merged_raw.strip()
            else:
                summary, sections = parse_structured_response(
                    merged_raw,
                    request.processingProfile,
                )
                if not summary.strip() or looks_like_json_leak(summary):
                    summary = await self._call_provider(
                        text="\n\n".join(partial_summaries),
                        target_ratio=request.targetRatio,
                        target_words=final_target_words,
                        original_word_count=original_word_count,
                        language=request.language,
                        quality=request.quality,
                        processing_profile=request.processingProfile,
                        mode="final_plain",
                    )
                    sections = []

        if looks_like_json_leak(summary) or not summary.strip():
            # Last resort: never show JSON; echo source for tiny inputs.
            summary = request.text.strip()
            sections = []

        summary_word_count = count_words(summary)
        logger.info(
            "Summary complete: original_words=%s summary_words=%s target_words=%s chunks=%s sections=%s",
            original_word_count,
            summary_word_count,
            final_target_words,
            len(chunks),
            len(sections),
        )

        return SummarizeResponse(
            summary=summary,
            chunks=len(chunks),
            model=self._last_model_label
            or self._gateway.resolve_model_label(request.quality),
            originalWordCount=original_word_count,
            summaryWordCount=summary_word_count,
            sections=sections,
        )

    async def _call_provider(
        self,
        *,
        text: str,
        target_ratio: float,
        target_words: int,
        original_word_count: int,
        language: SummaryLanguage,
        quality: SummaryQuality,
        processing_profile: ProcessingProfile,
        mode: str,
    ) -> str:
        try:
            result = await self._gateway.complete(
                CompletionRequest(
                    system_prompt=build_system_prompt(language, processing_profile),
                    user_prompt=build_user_prompt(
                        text=text,
                        target_ratio=target_ratio,
                        target_words=target_words,
                        original_word_count=original_word_count,
                        processing_profile=processing_profile,
                        mode=mode,
                    ),
                    quality=quality,
                    mode=mode,
                    target_words=target_words,
                )
            )
        except ProviderError as error:
            raise SummarizerError(error.message, error.status_code) from error

        self._last_model_label = result.model_label
        return result.text


def build_system_prompt(
    language: SummaryLanguage,
    processing_profile: ProcessingProfile,
) -> str:
    language_instruction = {
        SummaryLanguage.auto: (
            "Keep the summary in the same language as the source text. "
            "If the source mixes English and Vietnamese, preserve the natural meaning."
        ),
        SummaryLanguage.english: "Write the summary in English.",
        SummaryLanguage.vietnamese: "Write the summary in Vietnamese.",
    }[language]

    profile_instruction = {
        ProcessingProfile.research_paper: (
            "The user is summarizing research papers or academic PDFs. "
            "Prioritize research question, method, dataset, findings, limitations, "
            "numbers, citations mentioned in the source, and practical implications."
        ),
        ProcessingProfile.textbook: (
            "The user is summarizing textbooks, lecture notes, or study material. "
            "Prioritize key concepts, definitions, formulas, examples, and exam-ready takeaways."
        ),
        ProcessingProfile.meeting_notes: (
            "The user is summarizing meeting notes. Prioritize decisions, action items, owners, "
            "deadlines, risks, open questions, and next steps."
        ),
    }[processing_profile]

    return " ".join(
        [
            "You summarize documents for a commercial mobile app.",
            "Keep core ideas, decisions, numbers, names, and conclusions.",
            "Do not add facts that are not in the source.",
            "Use clear paragraphs or concise bullet points when helpful.",
            profile_instruction,
            language_instruction,
        ]
    )


def build_user_prompt(
    *,
    text: str,
    target_ratio: float,
    target_words: int,
    original_word_count: int,
    processing_profile: ProcessingProfile,
    mode: str,
) -> str:
    profile_task = profile_task_instruction(processing_profile, mode)
    wants_json = mode in {"final", "structure"}

    if mode == "chunk":
        task = (
            "Extract detailed notes from this document section. "
            "These notes will be merged later; do not compress aggressively yet. "
            + profile_task
        )
    elif mode == "section":
        task = (
            "Create this section's part of the final summary. "
            "This output will be concatenated with other section summaries, so cover this section in detail and do not compress aggressively. "
            + profile_task
        )
    elif mode == "structure":
        task = (
            "Reorganize the provided summary into the required structured JSON sections for this document type. "
            "Preserve meaning and concrete details; do not invent facts. "
            + profile_task
        )
    elif mode == "final_plain":
        task = (
            "Create the final polished summary for this document as plain text. "
            "Do not use JSON, markdown code fences, or section schemas. "
            + profile_task
        )
    else:
        task = "Create the final polished structured summary for this document. " + profile_task

    if target_ratio <= 0:
        length_instruction = (
            "The user selected 0%. Return the shortest useful summary possible, "
            "keeping only the single most essential idea."
        )
    elif mode == "chunk":
        length_instruction = (
            f"For this intermediate section, keep detailed notes around {target_words} words. "
            "The final summary length will be controlled after all sections are merged."
        )
    elif mode == "structure":
        length_instruction = (
            "Keep roughly the same level of detail as the source summary. "
            f"Across all section bodies combined, aim for about {target_words} words."
        )
    elif mode == "final_plain" and original_word_count < MIN_WORDS_FOR_STRUCTURED_OUTPUT:
        length_instruction = (
            "The source is short. Return a clear concise paraphrase of the meaning. "
            "If there is little to shorten, keep the essential wording in plain prose. "
            "Never return JSON or empty placeholders."
        )
    else:
        minimum_words = minimum_target_words(target_words)
        maximum_words = maximum_target_words(target_words)
        length_instruction = (
            f"The user selected {round(target_ratio * 100)}% of the original document. "
            f"The original document has about {original_word_count} words, so the final summary should be about {target_words} words. "
            f"This is a hard length requirement: write between {minimum_words} and {maximum_words} words across all section bodies combined. "
            "This percentage is based on the original document length, not on the current prompt or intermediate notes. "
            "Prefer being slightly longer over being too short, and never return a very short overview when a detailed summary is requested."
        )

    output_lines = [
        task,
        length_instruction,
        "Do not be overly concise. Include enough concrete details, names, numbers, decisions, arguments, evidence, and supporting points to reach the requested length.",
    ]
    if wants_json:
        output_lines.append(structured_output_instruction(processing_profile))
        output_lines.append("Do not wrap the JSON in markdown. Do not ask for more input.")
    else:
        output_lines.append(profile_output_instruction(processing_profile))
        output_lines.append("Return only the summary text. Do not ask for more input.")

    return "\n".join(
        [
            *output_lines,
            "",
            "<source_text>",
            text,
            "</source_text>",
        ]
    )


def profile_task_instruction(processing_profile: ProcessingProfile, mode: str) -> str:
    if processing_profile == ProcessingProfile.research_paper:
        return (
            "Treat the source as academic material. Extract the problem, method, "
            "key results, limitations, and why the work matters."
        )

    if processing_profile == ProcessingProfile.textbook:
        return (
            "Treat the source as study material. Extract concepts, definitions, "
            "examples, formulas, and memory-friendly takeaways."
        )

    if mode == "chunk":
        return (
            "Treat the source as meeting notes. Preserve decisions, tasks, owners, "
            "dates, blockers, and unresolved questions from this section."
        )

    return (
        "Treat the source as meeting notes. Convert it into a concise meeting recap "
        "with decisions, action items, owners, deadlines, risks, and next steps."
    )


def profile_output_instruction(processing_profile: ProcessingProfile) -> str:
    if processing_profile == ProcessingProfile.research_paper:
        return (
            "Prefer this structure when useful: Overview, Method, Key findings, "
            "Limitations, Why it matters."
        )

    if processing_profile == ProcessingProfile.textbook:
        return (
            "Prefer this structure when useful: Key concepts, Definitions, Examples, "
            "Important details, Quick review notes."
        )

    return (
        "Prefer this structure when useful: Summary, Decisions, Action items, "
        "Owners/deadlines, Open questions."
    )


def split_into_chunks(text: str, max_chars: int) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n")]
    paragraphs = [paragraph for paragraph in paragraphs if paragraph]

    if not paragraphs:
        return [text]

    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = ""

        if len(paragraph) <= max_chars:
            current = paragraph
        else:
            chunks.extend(split_long_paragraph(paragraph, max_chars))

    if current:
        chunks.append(current)

    return chunks


def split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    return [
        paragraph[index : index + max_chars]
        for index in range(0, len(paragraph), max_chars)
    ]


def minimum_target_words(target_words: int) -> int:
    return max(1, round(target_words * MIN_FINAL_TARGET_COVERAGE))


def maximum_target_words(target_words: int) -> int:
    return max(1, round(target_words * MAX_FINAL_TARGET_OVERAGE))


def target_word_count(original_word_count: int, target_ratio: float) -> int:
    if original_word_count <= 0 or target_ratio <= 0:
        return 0

    return max(1, min(original_word_count, round(original_word_count * target_ratio)))


def chunk_note_ratio(target_ratio: float) -> float:
    if target_ratio <= 0:
        return 0.6

    return min(1.0, max(0.6, target_ratio * 2))


def output_token_budget(target_words: int, max_output_tokens: int) -> int:
    if target_words <= 0:
        return min(max_output_tokens, 512)

    requested_tokens = max(1024, round(target_words * OUTPUT_TOKEN_TO_WORD_RATIO))
    return max(512, min(max_output_tokens, requested_tokens))


def should_use_sectioned_output(
    *,
    is_chunked: bool,
    target_words: int,
    max_output_tokens: int,
) -> bool:
    if not is_chunked or target_words <= 0:
        return False

    return target_words > single_call_word_capacity(max_output_tokens)


def single_call_word_capacity(max_output_tokens: int) -> int:
    return max(1200, round((max_output_tokens / OUTPUT_TOKEN_TO_WORD_RATIO) * 0.85))


def join_section_summaries(sections: list[str]) -> str:
    return "\n\n".join(section.strip() for section in sections if section.strip())


def count_words(text: str) -> int:
    words = [word for word in text.strip().split() if word]
    return len(words)
