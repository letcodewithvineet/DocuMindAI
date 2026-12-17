# DocuMind AI

DocuMind AI is a local-first Streamlit MVP for searching and working with PDF,
DOCX, and TXT documents. It extracts document text, keeps page metadata in
search chunks, uses local Sentence Transformers embeddings with FAISS, and
uses Gemini for grounded answers, summaries, and document categories.

## Setup

Use Python 3.10 or newer. From the repository directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set the Gemini API key as `GOOGLE_API_KEY` before starting the app:

```powershell
$env:GOOGLE_API_KEY = "your-api-key"
streamlit run app.py
```

The first index build downloads the `all-MiniLM-L6-v2` embedding model for local
inference. Set `GEMINI_MODEL` to override the default `gemini-2.5-flash` model.
Document text and retrieved excerpts are sent to Gemini for classification,
summaries, and generated answers. Embeddings and vector search run locally; the
API key is used only for Gemini requests.

## Use

1. Upload one or more PDF, DOCX, or TXT files in the sidebar.
2. Select **Build / refresh search index** to create the local FAISS index.
3. Ask document questions in **Chat**, summarize a selected file in
   **Summarizer**, or classify one in **Library**.

Answers include source document and page citations. If retrieval does not find
relevant text, the app clearly says it cannot answer from the uploaded
documents. If Gemini is unavailable, the optional extractive excerpts are
labelled as not AI-generated.

PDF page numbers come from the PDF. DOCX and TXT do not have stable page
metadata, so their extracted content is assigned page 1. OCR is not included;
scanned PDFs without an embedded text layer will not produce searchable text.

## Tests

Run the dependency-light unit tests with:

```powershell
python -m unittest discover -s tests
```
