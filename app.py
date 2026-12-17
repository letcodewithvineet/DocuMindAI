import streamlit as st

from documind.documents import DocumentLoadError, Page, load_document
from documind.gemini import GeminiError, GeminiService
from documind.retrieval import SearchResult, VectorStore, chunk_pages

MIN_SIMILARITY = 0.22

st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")
st.title("DocuMind AI")
st.caption("Ask questions about your documents, with answers grounded in page citations.")

if "documents" not in st.session_state:
    st.session_state.documents = {}
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def format_sources(results: list[SearchResult]) -> str:
    citations = list(
        dict.fromkeys(
            f"[{result.chunk.source}, p. {result.chunk.page_number}]"
            for result in results
        )
    )
    return "Sources: " + "; ".join(citations)


def format_extractive_fallback(results: list[SearchResult]) -> str:
    excerpts = [
        f"**[{item.chunk.source}, p. {item.chunk.page_number}]**\n\n"
        f"> {item.chunk.text}"
        for item in results[:3]
    ]
    return "**Extractive fallback — not AI-generated**\n\n" + "\n\n".join(excerpts)


with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Upload PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Add / replace uploaded documents", disabled=not uploads):
        loaded = 0
        for upload in uploads or []:
            try:
                pages = load_document(upload.name, upload.getvalue())
                if not any(page.text.strip() for page in pages):
                    st.warning(f"{upload.name}: no text could be extracted.")
                    continue
                st.session_state.documents[upload.name] = pages
                loaded += 1
            except DocumentLoadError as exc:
                st.error(str(exc))
        if loaded:
            st.session_state.vector_store = None
            st.session_state.chat_history = []
            st.success(f"Loaded {loaded} document(s).")

    st.caption(
        "PDF page numbers are preserved. DOCX and TXT are treated as page 1 "
        "because these formats do not store stable pagination."
    )
    st.checkbox(
        "Show extractive excerpts if Gemini is unavailable",
        value=True,
        key="show_fallback",
    )

    if st.session_state.documents:
        if st.button("Build / refresh search index"):
            all_chunks = []
            for filename, pages in st.session_state.documents.items():
                all_chunks.extend(chunk_pages(filename, pages))
            try:
                with st.spinner("Loading the local embedding model and indexing…"):
                    st.session_state.vector_store = VectorStore(all_chunks)
                st.session_state.chat_history = []
                st.success(f"Indexed {len(all_chunks)} text chunk(s).")
            except (RuntimeError, ValueError) as exc:
                st.session_state.vector_store = None
                st.error(str(exc))

    if st.session_state.documents and st.button("Clear all documents"):
        st.session_state.documents = {}
        st.session_state.vector_store = None
        st.session_state.chat_history = []
        st.rerun()

tabs = st.tabs(["Chat", "Summarizer", "Library"])

with tabs[0]:
    if st.session_state.vector_store is None:
        st.info("Upload documents, then build the search index to start chatting.")
    for entry in st.session_state.chat_history:
        with st.chat_message(entry["role"]):
            if entry.get("error"):
                st.error(entry["content"])
                if entry.get("fallback"):
                    st.markdown(entry["fallback"])
            else:
                st.markdown(entry["content"])

    question = st.chat_input(
        "Ask a question about your documents",
        disabled=st.session_state.vector_store is None,
    )
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                results = st.session_state.vector_store.search(question, top_k=5)
                relevant = [
                    result for result in results if result.score >= MIN_SIMILARITY
                ]
                if not relevant:
                    response_text = (
                        "I could not find enough information in the uploaded "
                        "documents to answer that."
                    )
                    st.markdown(response_text)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": response_text}
                    )
                else:
                    service = GeminiService()
                    with st.spinner("Finding an answer in your documents…"):
                        response_text = service.answer(question, relevant)
                    response_text = f"{response_text}\n\n{format_sources(relevant)}"
                    st.markdown(response_text)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": response_text}
                    )
            except GeminiError as exc:
                message = str(exc)
                st.error(message)
                fallback = ""
                if (
                    st.session_state.show_fallback
                    and "results" in locals()
                    and any(result.score >= MIN_SIMILARITY for result in results)
                ):
                    fallback_results = [
                        result for result in results if result.score >= MIN_SIMILARITY
                    ]
                    fallback = format_extractive_fallback(fallback_results)
                    st.markdown(fallback)
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": message,
                        "error": True,
                        "fallback": fallback,
                    }
                )
            except (RuntimeError, ValueError) as exc:
                message = str(exc)
                st.error(message)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": message, "error": True}
                )

with tabs[1]:
    if not st.session_state.documents:
        st.info("Upload a document to create a summary.")
    else:
        selected = st.selectbox("Choose a document", list(st.session_state.documents))
        if st.button("Summarize document"):
            pages: list[Page] = st.session_state.documents[selected]
            try:
                with st.spinner("Generating document summary…"):
                    summary = GeminiService().summarize(pages)
                st.markdown(summary)
            except GeminiError as exc:
                st.error(str(exc))
            except ValueError as exc:
                st.error(str(exc))

with tabs[2]:
    if not st.session_state.documents:
        st.info("No documents uploaded yet.")
    else:
        for filename, pages in st.session_state.documents.items():
            with st.expander(filename):
                extracted_pages = sum(bool(page.text.strip()) for page in pages)
                st.write(
                    f"{len(pages)} page(s) · {extracted_pages} page(s) with text"
                )
                if st.button("Classify document", key=f"classify-{filename}"):
                    try:
                        with st.spinner("Classifying document…"):
                            category = GeminiService().classify(pages)
                        st.success(f"Category: {category}")
                    except GeminiError as exc:
                        st.error(str(exc))
                    except ValueError as exc:
                        st.error(str(exc))
