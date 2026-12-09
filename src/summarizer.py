import re
import pymupdf
import json

from src.llm import ask_ollama, ask_gemini
from src.rag_pipeline import is_reference_chunk


def mark_ocr_uncertainty(text):
    """Flag known OCR-corrupted symbols without guessing their meaning."""

    suspicious_patterns = [
        r"\bJor\b",
        r"\bJ[;¢]\b",
        r"\bJ[0-9]\b",
    ]

    for pattern in suspicious_patterns:
        text = re.sub(
            pattern,
            lambda match: f"[OCR UNCERTAIN: {match.group(0)}]",
            text,
            flags=re.IGNORECASE
        )

    return text


def run_ai(prompt, mode):
    if mode == "Offline":
        return ask_ollama(prompt), "Ollama (Offline)"

    if mode == "Online":
        return ask_gemini(prompt), "Gemini (Online)"

    try:
        return ask_gemini(prompt), "Gemini (Online)"
    except Exception:
        return ask_ollama(prompt), "Ollama (Offline fallback)"


def summarize_text(text, mode):
    prompt = f"""
You are StudyMate AI, a PDF study tutor.

Summarize ONLY the supplied PDF content.

Rules:
1. Do not invent information.
2. Preserve technical terminology.
3. Include important definitions and concepts.
4. Use simple student-friendly language.
5. Avoid repetition.
6. Do not invent formulas.

PDF CONTENT:
{text}

Create a clear, structured summary.
"""
    return run_ai(prompt, mode)


def summarize_chunks(chunks, mode="Offline", batch_size=8):
    if not chunks:
        raise ValueError("No PDF content is available.")

    summaries = []
    engine = ""

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        text = "\n\n".join(
            f"[PDF Page {c['page_number']}]\n{c['text']}"
            for c in batch
        )

        summary, engine = summarize_text(text, mode)
        summaries.append(summary)

    final_prompt = f"""
Combine these section summaries into one complete,
student-friendly summary of the PDF.

Use only the supplied summaries.
Remove repeated points.
Preserve important technical concepts.
Do not invent facts or formulas.

SECTION SUMMARIES:
{chr(10).join(summaries)}
"""

    final_summary, engine = run_ai(final_prompt, mode)
    return final_summary, engine


# ==========================================
# CHAPTER DETECTION
# ==========================================

def _is_reference_section_start(text):
    """
    Detect whether a page begins the references section.
    """

    beginning = re.sub(
        r"\s+",
        " ",
        (text or "").lower()
    ).strip()

    return bool(
        re.match(
            r"^(?:\d+\s+)?(?:references|bibliography|works cited)\b",
            beginning
        )
    )




def get_chapters(pdf_bytes, chunks=None):
    if not chunks:
        raise ValueError("PDF chunks are not available.")

    # Combine chunks belonging to each physical PDF page.
    pages = {}

    for chunk in chunks:
        page_no = chunk.get("page_number")
        if page_no is not None:
            pages.setdefault(page_no, []).append(
                chunk.get("text", "")
            )

    page_text = {
        page: " ".join(texts)
        for page, texts in pages.items()
    }

    if not page_text:
        raise ValueError("No readable PDF pages found.")

    numbers = {
        "1": 1, "one": 1,
        "2": 2, "two": 2,
        "3": 3, "three": 3,
        "4": 4, "four": 4,
        "5": 5, "five": 5,
        "6": 6, "six": 6,
        "7": 7, "seven": 7,
        "8": 8, "eight": 8,
        "9": 9, "nine": 9,
        "10": 10, "ten": 10
    }

    pattern = re.compile(
        r"\bchapter\s*[:.\-]?\s*"
        r"(10|1|2|3|4|5|6|7|8|9|"
        r"one|two|three|four|five|six|seven|eight|nine|ten)\b",
        re.IGNORECASE
    )

    detected = {}
    last_number = 0

    # Ignore chapter references until Chapter 1 is found.
    for page_no in sorted(page_text):

        if page_no <= 8:
            continue

        text = page_text[page_no]

        for match in pattern.finditer(text):
            number = numbers[match.group(1).lower()]

            if last_number == 0:
                if number == 1:
                    detected[1] = page_no
                    last_number = 1
                    break

            elif number == last_number + 1:
                detected[number] = page_no
                last_number = number
                break

    # Find Chapter 2 by its actual title if OCR misses its heading.
    for page_no in sorted(page_text):
        normalized = re.sub(
            r"[^a-z]",
            "",
            page_text[page_no].lower()
        )

        if "circuittechniquesforlowpowerdesign" in normalized:
            if 1 in detected and page_no > detected[1]:
                detected.setdefault(2, page_no)
            break

    if 1 not in detected:
        raise ValueError("Chapter 1 could not be detected.")

    # Detect the beginning of the references section.
    reference_start = None

    for page_no in sorted(page_text):
        page_content = page_text[page_no][:1500]

        if re.search(
            r"\b(references|bibliography)\b",
            page_content,
            re.IGNORECASE
        ):
            reference_start = page_no
            break

    chapters = []
    chapter_numbers = sorted(detected)

    for i, number in enumerate(chapter_numbers):

        start = detected[number]

        if i + 1 < len(chapter_numbers):
            end = detected[chapter_numbers[i + 1]] - 1
        else:
            end = max(page_text)

        # Never include the references section.
        if reference_start is not None:
            end = min(end, reference_start - 1)

        if end >= start:
            chapters.append({
                "title": f"Chapter {number}",
                "start": start,
                "end": end
            })

    return chapters



# ==========================================
# CHAPTER SUMMARY
# ==========================================


def summarize_chapter(chunks, chapter, mode="Offline"):

    # STEP 1: Select all chunks belonging to this chapter.
    selected = [
        c for c in chunks
        if c.get("page_number") is not None
        and chapter["start"] <= c["page_number"] <= chapter["end"]
        and not is_reference_chunk(c.get("text", ""))
    ]

    if not selected:
        return "No readable content found in this chapter.", "None"

    selected.sort(
        key=lambda c: (
            c["page_number"],
            c.get("chunk_id", 0)
        )
    )

    chapter_title = chapter["title"]
    page_range = f"{chapter['start']}–{chapter['end']}"

    # STEP 2: Summarize smaller batches to avoid context overflow.
    batch_size = 6
    summaries = []
    engine = ""

    for i in range(0, len(selected), batch_size):

        batch = selected[i:i + batch_size]

        text = "\n\n".join(
            f"[PDF Page {c['page_number']}]\n"
            f"{mark_ocr_uncertainty(c.get('text', ''))}"
            for c in batch
        )

        prompt = f"""
You are StudyMate AI, an engineering study tutor.

Summarize this part of {chapter_title}.

Use ONLY the supplied PDF content.

IMPORTANT:
- Cover every important concept in this batch.
- Preserve technical definitions and terminology.
- Explain concepts clearly.
- Include physical PDF page numbers.
- Do not invent facts or equations.
- Do not include references, bibliography or author details.
- Do not summarize content that is not supplied.
- Keep the summary concise but informative.

PDF CONTENT:
{text}

Write a structured section summary.
"""

        result, engine = run_ai(prompt, mode)
        summaries.append(result.strip())

    # STEP 3: Combine summaries in smaller groups.
    # This prevents a huge final prompt from losing earlier sections.
    group_size = 4

    while len(summaries) > group_size:

        reduced_summaries = []

        for i in range(0, len(summaries), group_size):

            group = summaries[i:i + group_size]

            combined = "\n\n".join(
                f"PART {j + 1}:\n{item}"
                for j, item in enumerate(group)
            )

            prompt = f"""
You are combining study summaries from {chapter_title}.

Combine ALL important information below.

STRICT RULES:
- Preserve every important technical concept.
- Do not omit definitions or explanations.
- Remove repeated information.
- Preserve available PDF page numbers.
- Do not invent facts or equations.
- Do not include references, bibliography or author details.
- Use ONLY the supplied summaries.

SUMMARIES:
{combined}

Write a concise but complete combined summary.
"""

            result, engine = run_ai(prompt, mode)
            reduced_summaries.append(result.strip())

        summaries = reduced_summaries

    # STEP 4: Generate the final chapter summary.
    combined_content = "\n\n".join(
        summaries
    )

    final_prompt = f"""
You are StudyMate AI, an academic PDF study assistant.

Create a complete, detailed study summary of:

{chapter_title}

PDF page range: {page_range}

Use ONLY the supplied summaries.

STRICT INSTRUCTIONS:
1. Cover all important topics from every supplied summary.
2. Preserve technical definitions and explanations.
3. Explain concepts in student-friendly language.
4. Include important mechanisms and design techniques.
5. Avoid repeated explanations.
6. Preserve available PDF page numbers.
7. Do not invent facts or equations.
8. Do not add outside information.
9. Do not include a References or Bibliography section.
10. Do not list author names, books or research papers.
11. Do not omit earlier sections in favour of later sections.

Organize the summary using suitable headings based on the
actual topics in the supplied content.

BATCH SUMMARIES:
{combined_content}

Generate the complete chapter summary.
"""

    final_summary, engine = run_ai(final_prompt, mode)

    # STEP 5: Remove unwanted reference sections.
    final_summary = re.sub(
        r"(?ims)^\s*#{0,6}\s*(?:references|bibliography|works cited)\s*:?.*$",
        "",
        final_summary
    )

    final_summary = re.sub(
        r"(?im)^\s*[-*]\s*\[\d+\].*$",
        "",
        final_summary
    )

    # STEP 6: Remove duplicate chapter heading.
    final_summary = re.sub(
        r"(?im)^\s*#{1,6}\s*Chapter\s+\d+\s+Summary\s*\n*",
        "",
        final_summary,
        count=1
    )

    final_summary = final_summary.strip()

    final_summary = (
        f"### {chapter_title} Summary\n\n"
        f"{final_summary}"
    )
    return final_summary, engine
# ==========================================
# REVISION NOTES
# ==========================================
def generate_revision_notes(chunks, chapter, mode="Offline"):
    selected = [
        c for c in chunks
        if c.get("page_number") is not None
        and chapter["start"] <= c["page_number"] <= chapter["end"]
        and not is_reference_chunk(c.get("text", ""))
    ]

    if not selected:
        return "No readable content found in this chapter.", "None"

    selected.sort(
        key=lambda c: (
            c["page_number"],
            c.get("chunk_id", 0)
        )
    )

    batch_notes = []
    engine = ""

    # STEP 1: Extract key information from smaller batches.
    for i in range(0, len(selected), 12):

        batch = selected[i:i + 12]

        text = "\n\n".join(
            f"[PDF Page {c['page_number']}]\n"
            f"{mark_ocr_uncertainty(c['text'])}"
            for c in batch
        )

        prompt = f"""
You are extracting study information from a PDF.

Use ONLY the supplied content.

Extract ONLY:
- Important concepts explained in the chapter.
- Definitions explicitly given in the chapter.
- Important technical points.
- Clearly readable equations with their original symbols.
- Figure numbers and their actual topics.

STRICT RULES:
- Ignore references, bibliography, citations and author details.
- Ignore acknowledgements and publication information.
- Do not invent definitions or equations.
- Do not guess unclear OCR symbols.
- Do not include general introductions or conclusions.
- Do not repeat information.
- Preserve physical PDF page numbers.

RULES:
- Do not create revision notes yet.
- Do not generate exam questions.
- Do not repeat information.
- Do not add outside knowledge.
- Preserve technical terms exactly.
- Do not guess OCR-corrupted words or symbols.
- Include the physical PDF page number.
- Keep the extraction concise.

PDF CONTENT:
{text}
"""

        result, engine = run_ai(prompt, mode)

        batch_notes.append(result)

    # STEP 2: Combine extracted information.
    final_prompt = f"""
You are StudyMate AI.

Create ONE concise set of exam-oriented revision notes.

Chapter: {chapter['title']}
PDF page range: {chapter['start']}–{chapter['end']}

Use ONLY the extracted information below.

Follow this exact structure:

## 1. Chapter Overview
Write a short overview.

## 2. Important Concepts
Explain each important concept once.

## 3. Important Definitions
Include only definitions supported by the source.

## 4. Key Technical Points
List important technical details.

## 5. Important Short-Answer Questions
Create questions only from clearly explained topics.

## 6. Important Long-Answer Questions
Include only major topics sufficiently explained in the source.

## 7. Equations and Formulas
Include only clearly readable equations.
Do not derive or reconstruct equations.

STRICT RULES:
- Output ONLY the seven specified headings.
- Each heading must appear exactly once.
- Do not create additional headings.
- Do not include references or bibliography.
- Remove duplicate concepts and explanations.
- Never invent technical definitions or equations.
- Preserve original technical symbols.
- If OCR is unclear, write "Unclear in source PDF".
- Include physical PDF page numbers.
- Do not write a generic introduction or conclusion.
- Do not add conversational closing sentences.
- Keep the notes concise and exam-oriented.

If information is unavailable, state:
"Not clearly available in the extracted PDF content."

EXTRACTED INFORMATION:
{chr(10).join(batch_notes)}
"""

    final_notes, final_engine = run_ai(final_prompt, mode)

    return final_notes, final_engine


# ==========================================
# MCQ GENERATION
# ==========================================

def generate_mcqs(chunks, chapter, mode="Offline", num_questions=5):

    selected = [
        c for c in chunks
        if c.get("page_number") is not None
        and chapter["start"] <= c["page_number"] <= chapter["end"]
        and not is_reference_chunk(c.get("text", ""))
    ]

    if not selected:
        raise ValueError(
            "No readable content found in this chapter."
        )

    selected.sort(
        key=lambda c: (
            c["page_number"],
            c.get("chunk_id", 0)
        )
    )

    # Select up to 18 evenly distributed chunks.
    max_chunks = 18

    if len(selected) > max_chunks:

        indices = [
            round(
                i * (len(selected) - 1) / (max_chunks - 1)
            )
            for i in range(max_chunks)
        ]

        selected = [
            selected[i]
            for i in indices
        ]

    # Prepare compact source text.
    text = "\n\n".join(
        f"[PDF Page {c['page_number']}]\n"
        f"{mark_ocr_uncertainty(c['text'])[:1200]}"
        for c in selected
    )

    prompt = f"""
You are StudyMate AI.

Create exactly {num_questions} multiple-choice questions
from the supplied PDF chapter content.

STRICT RULES:
- Use ONLY the supplied PDF content.
- Do not add outside knowledge.
- Each question must have exactly four options.
- Only one option must be correct.
- Avoid duplicate questions.
- Cover different concepts from the supplied content.
- Keep questions clear and student-friendly.
- Include a short source-based explanation.
- Ignore unclear OCR information.

Return ONLY valid JSON in this exact structure:

{{
  "questions": [
    {{
      "question": "Question text",
      "options": [
        "Option A",
        "Option B",
        "Option C",
        "Option D"
      ],
      "correct_answer": 0,
      "explanation": "Short explanation"
    }}
  ]
}}

IMPORTANT:
- correct_answer must be an integer from 0 to 3.
- Do not include Markdown code fences.
- Do not include text outside the JSON.

CHAPTER CONTENT:
{text}
"""

    # Only ONE AI call is needed.
    result, engine = run_ai(prompt, mode)

    try:
        data = json.loads(result)

    except json.JSONDecodeError:

        match = re.search(
            r"\{.*\}",
            result,
            re.DOTALL
        )

        if not match:
            raise ValueError(
                "AI did not return valid MCQ data."
            )

        data = json.loads(match.group(0))

    questions = data.get("questions", [])

    if len(questions) != num_questions:
        raise ValueError(
            f"Expected {num_questions} questions, "
            f"but received {len(questions)}."
        )

    for question in questions:

        if (
            not isinstance(question.get("question"), str)
            or not isinstance(question.get("options"), list)
            or len(question["options"]) != 4
            or not all(
                isinstance(option, str)
                for option in question["options"]
            )
            or type(question.get("correct_answer")) is not int
            or question["correct_answer"] not in range(4)
            or not isinstance(question.get("explanation"), str)
        ):
            raise ValueError(
                "The AI generated an invalid MCQ."
            )

    return questions, engine