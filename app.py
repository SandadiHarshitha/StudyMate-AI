
import streamlit as st
import pymupdf
import hashlib
import io

from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from src.pdf_processor import process_pdf_with_cache
from src.rag_pipeline import (
    build_rag_pipeline,
    retrieve_relevant_chunks
)
from src.llm import generate_answer, generate_general_answer
from src.summarizer import (
    get_chapters,
    summarize_chunks,
    summarize_chapter,
    generate_revision_notes,
    generate_mcqs
)


# ==========================================
# CREATE REVISION NOTES PDF
# ==========================================

def create_revision_pdf(notes, chapter_title):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    story = [
        Paragraph(
            "StudyMate AI - Revision Notes",
            styles["Title"]
        ),
        Paragraph(
            escape(chapter_title),
            styles["Heading2"]
        ),
        Spacer(1, 15)
    ]

    for line in notes.splitlines():

        line = line.strip()

        if not line:
            story.append(Spacer(1, 5))

        elif line.startswith("## "):
            story.append(
                Paragraph(
                    escape(line[3:]),
                    styles["Heading2"]
                )
            )

        elif line.startswith("### "):
            story.append(
                Paragraph(
                    escape(line[4:]),
                    styles["Heading3"]
                )
            )

        else:
            line = line.replace("**", "")

            story.append(
                Paragraph(
                    escape(line),
                    styles["BodyText"]
                )
            )

    doc.build(story)

    return buffer.getvalue()


# ==========================================
# STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="StudyMate AI",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================

defaults = {
    "chunks": None,
    "index": None,
    "pdf_hash": None,
    "chat_history": [],
    "pdf_summary": None,
    "chapter_summaries": {},
    "mcq_questions": None,
    "mcq_engine": None,
    "mcq_answers": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("📚 StudyMate AI")
st.write("Your personal AI-powered study assistant.")


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

mode = st.sidebar.radio(
    "Choose your mode:",
    ["General AI Assistant", "PDF Study Assistant"]
)

st.sidebar.divider()

ai_mode = st.sidebar.selectbox(
    "Choose AI engine:",
    ["Offline", "Online", "Auto"]
)

if ai_mode == "Offline":
    st.sidebar.success("Local Qwen selected")

elif ai_mode == "Online":
    st.sidebar.info("Gemini selected")

else:
    st.sidebar.info("Gemini first, Qwen fallback")


# ==========================================
# ==========================================
# GENERAL AI ASSISTANT
# ==========================================



if mode == "General AI Assistant":

    st.header("General AI Assistant")

    st.write(
        "Ask anything and get explanations from your selected AI engine."
    )

    if "general_chat_history" not in st.session_state:
        st.session_state.general_chat_history = []

    # Clear Chat
    if st.button("🗑️ Clear Chat"):
        st.session_state.general_chat_history = []
        st.rerun()

    # Display previous messages
    for chat in st.session_state.general_chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.markdown(chat["answer"])
            st.caption(f"AI engine: {chat['engine']}")

    # Export conversation
    if st.session_state.general_chat_history:

        chat_text = ""

        for i, chat in enumerate(
            st.session_state.general_chat_history,
            start=1
        ):
            chat_text += f"Question {i}:\n"
            chat_text += chat["question"] + "\n\n"
            chat_text += "StudyMate AI Answer:\n"
            chat_text += chat["answer"] + "\n\n"
            chat_text += f"AI Engine: {chat['engine']}\n"
            chat_text += "\n" + "-" * 50 + "\n\n"

        st.download_button(
            label="📥 Download Chat History",
            data=chat_text,
            file_name="StudyMate_Chat_History.txt",
            mime="text/plain"
        )

    # New question input
    question = st.chat_input("Ask your question...")

    if question:

        try:
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):

                with st.spinner("Thinking..."):

                    answer, engine = generate_general_answer(
                        question,
                        ai_mode,
                        st.session_state.general_chat_history
                    )

                st.markdown(answer)
                st.caption(f"AI engine: {engine}")

            st.session_state.general_chat_history.append({
                "question": question,
                "answer": answer,
                "engine": engine
            })

            st.rerun()

        except Exception as error:
            st.error(f"AI error: {error}")






# KEEP YOUR EXISTING PDF STUDY ASSISTANT ELSE SECTION BELOW



# ==========================================
# PDF STUDY ASSISTANT
# ==========================================

else:

    st.header("Study from your PDF")

    uploaded_file = st.file_uploader(
        "Upload your study PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        pdf_bytes = uploaded_file.getvalue()

        pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()

        # Reset application data when a new PDF is uploaded
        if st.session_state.pdf_hash != pdf_hash:

            st.session_state.pdf_hash = pdf_hash
            st.session_state.chunks = None
            st.session_state.index = None
            st.session_state.chat_history = []
            st.session_state.pdf_summary = None
            st.session_state.chapter_summaries = {}

            st.session_state.mcq_questions = None
            st.session_state.mcq_engine = None
            st.session_state.mcq_answers = None

        st.success("PDF uploaded successfully!")

        doc = pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        total_pages = len(doc)
        doc.close()

        st.write("Total pages:", total_pages)


        # ==========================================
        # PROCESS PDF
        # ==========================================

        if st.button("Process PDF"):

            try:

                with st.spinner("Reading and processing PDF..."):

                    chunks = process_pdf_with_cache(pdf_bytes)

                if not chunks:

                    st.warning("No readable text found in this PDF.")

                    st.session_state.chunks = None
                    st.session_state.index = None

                else:

                    with st.spinner(
                        "Creating embeddings and vector database..."
                    ):

                        index = build_rag_pipeline(chunks)

                    st.session_state.chunks = chunks
                    st.session_state.index = index

                    st.session_state.chat_history = []
                    st.session_state.pdf_summary = None
                    st.session_state.chapter_summaries = {}

                    st.success("PDF is ready for studying!")

                    st.metric(
                        "Total chunks created",
                        len(chunks)
                    )

            except Exception as error:

                st.error(f"Error processing PDF: {error}")


        # ==========================================
        # DISPLAY FEATURES AFTER PDF PROCESSING
        # ==========================================

        if (
            st.session_state.chunks is not None
            and st.session_state.index is not None
        ):

            st.divider()

            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "PDF Summary",
                "Chapter Summary",
                "Ask Questions",
                "Revision Notes",
                "MCQ Quiz"
            ])


            # ==========================================
            # TAB 1: PDF SUMMARY
            # ==========================================

            with tab1:

                st.subheader("Full PDF Summary")

                if st.button("Generate PDF Summary"):

                    try:

                        with st.spinner("Generating PDF summary..."):

                            summary, engine = summarize_chunks(
                                st.session_state.chunks,
                                ai_mode
                            )

                        st.session_state.pdf_summary = {
                            "summary": summary,
                            "engine": engine
                        }

                    except Exception as error:

                        st.error(f"Summary error: {error}")


                if st.session_state.pdf_summary:

                    st.caption(
                        "AI engine: "
                        + st.session_state.pdf_summary["engine"]
                    )

                    st.markdown(
                        st.session_state.pdf_summary["summary"]
                    )


            # ==========================================
            # TAB 2: CHAPTER SUMMARY
            # ==========================================

            with tab2:

                st.subheader("Chapter-wise Summary")

                try:

                    # Corrected: get_chapters accepts one argument
                    chapters = get_chapters(pdf_bytes,
                        st.session_state.chunks
                    )

                    if not chapters:

                        st.warning(
                            "No chapters could be detected automatically "
                            "from this PDF's OCR text."
                        )

                    else:

                        chapter_names = [
                            chapter["title"]
                            for chapter in chapters
                        ]

                        selected_name = st.selectbox(
                            "Select a chapter:",
                            chapter_names,
                            key="selected_chapter"
                        )

                        selected_chapter = next(
                            chapter for chapter in chapters
                            if chapter["title"] == selected_name
                        )

                        st.caption(
                            f"Detected PDF pages: "
                            f"{selected_chapter['start']}–"
                            f"{selected_chapter['end']}"
                        )

                        if st.button("Generate Chapter Summary"):

                            try:

                                with st.spinner(
                                    "Generating chapter summary..."
                                ):

                                    summary, engine = summarize_chapter(
                                        st.session_state.chunks,
                                        selected_chapter,
                                        ai_mode
                                    )

                                chapter_key = (
                                    f"{selected_name}_"
                                    f"{selected_chapter['start']}_"
                                    f"{selected_chapter['end']}"
                                )

                                st.session_state.chapter_summaries[
                                    chapter_key
                                ] = {
                                    "summary": summary,
                                    "engine": engine
                                }

                            except Exception as error:

                                st.error(
                                    f"Chapter summary error: {error}"
                                )


                        chapter_key = (
                            f"{selected_name}_"
                            f"{selected_chapter['start']}_"
                            f"{selected_chapter['end']}"
                        )

                        if chapter_key in st.session_state.chapter_summaries:

                            result = st.session_state.chapter_summaries[
                                chapter_key
                            ]

                            st.caption(
                                "AI engine: " + result["engine"]
                            )

                            st.markdown(result["summary"])

                except Exception as error:

                    st.error(
                        f"Chapter detection error: {error}"
                    )


            # ==========================================
            # TAB 3: ASK QUESTIONS
            # ==========================================

            with tab3:

                st.subheader("Ask Questions About Your PDF")

                for i, chat in enumerate(
                    reversed(st.session_state.chat_history),
                    start=1
                ):

                    with st.expander(
                        f"Question {i}: {chat['question']}"
                    ):

                        st.markdown(chat["answer"])

                        st.caption(
                            f"AI engine: {chat['engine']}"
                        )

                        if chat["pages"]:

                            st.caption(
                                "Retrieved PDF pages: "
                                + ", ".join(map(str, chat["pages"]))
                            )


                question = st.text_input(
                    "Enter your question:",
                    key="pdf_question"
                )


                if st.button("Ask StudyMate AI"):

                    if question.strip():

                        try:

                            with st.spinner("Searching your PDF..."):

                                results = retrieve_relevant_chunks(
                                    question,
                                    st.session_state.chunks,
                                    st.session_state.index,
                                    k=8,
                                    max_results=5
                                )


                            if results:

                                with st.spinner(
                                    f"Generating answer using {ai_mode} mode..."
                                ):

                                    answer, engine = generate_answer(
                                    question,
                                    results,
                                    ai_mode
                                )


                                rejected = answer.strip().startswith(
                                    "This topic was not found in the uploaded PDF."
                                )


                                retrieved_pages = (
                                    sorted({
                                        chunk.get("page_number")
                                        for chunk in results
                                        if chunk.get("page_number") is not None
                                    })
                                    if not rejected
                                    else []
                                )


                                st.subheader("StudyMate AI Answer")

                                st.caption(
                                    f"AI engine: {engine}"
                                )

                                st.markdown(answer)


                                if not rejected:

                                    st.divider()

                                    st.subheader(
                                        "Retrieved PDF References"
                                    )

                                    st.write(
                                        "**Retrieved pages:** "
                                        + ", ".join(
                                            map(str, retrieved_pages)
                                        )
                                    )

                                    for chunk in results:

                                        page = chunk.get(
                                            "page_number",
                                            "Unknown"
                                        )

                                        chunk_id = chunk.get(
                                            "chunk_id",
                                            "Unknown"
                                        )

                                        with st.expander(
                                            f"Page {page} | Chunk {chunk_id}"
                                        ):

                                            st.write(
                                                chunk.get("text", "")
                                            )

                                            score = chunk.get(
                                                "similarity_score"
                                            )

                                            if isinstance(
                                                score,
                                                (int, float)
                                            ):

                                                st.caption(
                                                    f"Similarity score: {score:.4f}"
                                                )

                                            else:

                                                st.caption(
                                                    "Retrieved as neighbouring context"
                                                )


                                st.session_state.chat_history.append({
                                    "question": question,
                                    "answer": answer,
                                    "pages": retrieved_pages,
                                    "engine": engine
                                })


                            else:

                                st.warning(
                                    "No relevant information found."
                                )

                        except Exception as error:

                            st.error(
                                f"Error generating answer: {error}"
                            )

                    else:

                        st.warning("Please enter a question.")


            # ==========================================
            # TAB 4: REVISION NOTES
            # ==========================================

            with tab4:

                st.subheader("Exam-Oriented Revision Notes")

                st.write(
                    "Generate revision notes from your selected PDF chapter."
                )

                try:

                    # Corrected: get_chapters accepts one argument
                    chapters = get_chapters(pdf_bytes,
                        st.session_state.chunks
                    )

                    if chapters:

                        chapter_names = [
                            chapter["title"]
                            for chapter in chapters
                        ]

                        revision_name = st.selectbox(
                            "Select chapter for revision:",
                            chapter_names,
                            key="revision_chapter"
                        )

                        revision_chapter = next(
                            chapter for chapter in chapters
                            if chapter["title"] == revision_name
                        )


                        if st.button(
                            "Generate Revision Notes",
                            key="generate_revision_notes"
                        ):

                            with st.spinner(
                                "Preparing exam-oriented revision notes..."
                            ):

                                notes, engine = generate_revision_notes(
                                    st.session_state.chunks,
                                    revision_chapter,
                                    ai_mode
                                )

                            st.caption(
                                "AI engine: " + engine
                            )

                            st.markdown(notes)


                            pdf_data = create_revision_pdf(
                                notes,
                                revision_chapter["title"]
                            )

                            st.download_button(
                                label="Download Revision Notes (PDF)",
                                data=pdf_data,
                                file_name="StudyMate_Revision_Notes.pdf",
                                mime="application/pdf"
                            )

                    else:

                        st.warning(
                            "No chapters detected in this PDF."
                        )

                except Exception as error:

                    st.error(
                        f"Revision notes error: {error}"
                    )


            # ==========================================
            # TAB 5: MCQ QUIZ
            # ==========================================

            with tab5:

                st.subheader("Chapter-wise MCQ Quiz")

                st.write(
                    "Generate multiple-choice questions from your uploaded PDF."
                )

                try:

                    # Corrected: get_chapters accepts one argument
                    chapters = get_chapters(pdf_bytes,
                        st.session_state.chunks
                    )

                    if chapters:

                        chapter_names = [
                            chapter["title"]
                            for chapter in chapters
                        ]

                        selected_mcq_name = st.selectbox(
                            "Select chapter:",
                            chapter_names,
                            key="mcq_chapter"
                        )

                        mcq_chapter = next(
                            chapter for chapter in chapters
                            if chapter["title"] == selected_mcq_name
                        )


                        num_questions = st.selectbox(
                            "Number of questions:",
                            [5, 10],
                            key="mcq_count"
                        )


                        if st.button(
                            "Generate MCQ Quiz",
                            key="generate_mcq_quiz"
                        ):

                            with st.spinner(
                                "Generating MCQs from your PDF..."
                            ):

                                questions, engine = generate_mcqs(
                                    st.session_state.chunks,
                                    mcq_chapter,
                                    ai_mode,
                                    num_questions
                                )

                            st.session_state.mcq_questions = questions
                            st.session_state.mcq_engine = engine
                            st.session_state.mcq_answers = None


                        if st.session_state.get("mcq_questions"):

                            questions = st.session_state.mcq_questions

                            st.caption(
                                "AI engine: "
                                + st.session_state.mcq_engine
                            )


                            with st.form("mcq_quiz_form"):

                                answers = []

                                for i, question in enumerate(questions):

                                    st.markdown(
                                        f"**Q{i + 1}. {question['question']}**"
                                    )

                                    answer = st.radio(
                                        "Choose your answer:",
                                        question["options"],
                                        key=f"mcq_answer_{i}",
                                        index=None
                                    )

                                    answers.append(answer)


                                submitted = st.form_submit_button(
                                    "Submit Quiz"
                                )


                            if submitted:

                                st.session_state.mcq_answers = answers


                            if st.session_state.mcq_answers is not None:

                                answers = st.session_state.mcq_answers

                                score = 0

                                for i, question in enumerate(questions):

                                    correct_index = question["correct_answer"]

                                    correct_option = question["options"][
                                        correct_index
                                    ]

                                    st.divider()

                                    st.markdown(
                                        f"**Question {i + 1}: "
                                        f"{question['question']}**"
                                    )


                                    if answers[i] == correct_option:

                                        score += 1

                                        st.success("Correct answer!")

                                    else:

                                        st.error(
                                            f"Incorrect. Correct answer: {correct_option}"
                                        )


                                    st.write(
                                        "Explanation: "
                                        + question["explanation"]
                                    )


                                st.divider()

                                st.subheader(
                                    f"Your Score: {score}/{len(questions)}"
                                )


                                if st.button(
                                    "Generate New Quiz",
                                    key="new_mcq_quiz"
                                ):

                                    st.session_state.mcq_questions = None
                                    st.session_state.mcq_answers = None

                                    st.rerun()

                    else:

                        st.warning(
                            "No chapters detected in this PDF."
                        )

                except Exception as error:

                    st.error(
                        f"MCQ generation error: {error}"
                    )
