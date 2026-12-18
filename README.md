# DocuMind AI

DocuMind AI is a Streamlit document Q&A and summarization app for PDF, DOCX,
and TXT files. MongoDB Atlas is the required source of truth for documents,
chat history, extracted page text, embeddings, and vector search. The app does
not use a local database or local vector index. Sentence Transformers creates
embeddings on the app machine; vectors are saved and searched in Atlas Vector
Search. Gemini generates grounded answers, summaries, and document categories.

## Requirements

- Python 3.10+
- A MongoDB Atlas cluster that supports Atlas Vector Search
- A MongoDB database user with read/write access and permission to create/list
  search indexes
- A Gemini API key configured as `GOOGLE_API_KEY`
- Outbound network access from the app machine to Atlas and the model download
  host on first use

## Install

From the repository directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set:

```dotenv
GOOGLE_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-3.5-flash-lite
MONGODB_URI=mongodb+srv://<db_username>:<db_password>@<cluster-url>/?retryWrites=true&w=majority
MONGODB_DATABASE=DocuMindAI
DOCUMIND_WORKSPACE_ID=default
```

Use your Atlas connection string and allow the app machine's IP in Atlas
Network Access. If the database password contains reserved URL characters,
percent-encode them in the URI. Keep `.env` private; it is excluded from Git.
Never commit API keys, connection strings, or database passwords. Restart the
app after changing `.env`.

## Run

```powershell
streamlit run app.py
```

Open `http://localhost:8501`. The bundled project PDFs are imported into the
configured Atlas workspace on first launch. Upload PDF, DOCX, or TXT files in
the sidebar to add more. Choose **Build / refresh Atlas vector index** to
generate embeddings and store vectors in MongoDB. Atlas can take a few minutes
to build a newly created vector index; the app displays index status and
explains if it is not ready yet.

Ask questions in **Ask documents** for answers with document and page
citations. If relevant evidence is not found, the app says so rather than
inventing an answer. When Gemini is unavailable, optional retrieved excerpts
are labelled as extractive fallback and not AI-generated. Use **Summarize** to
summarize a document and **Library** to classify it.

## Data and privacy

MongoDB Atlas is required. Without a working `MONGODB_URI`, document upload,
chat, summarization, classification, and vector search are unavailable; the
app does not silently fall back to local persistence. Extracted pages and chat
history are stored in the configured workspace. Rebuilding the index saves
embeddings and text chunks in the `document_chunks` collection. Search activity
is stored in `searches`.

The default workspace ID is `default`; choose a different
`DOCUMIND_WORKSPACE_ID` to isolate another workspace. This MVP does not provide
user authentication or access control, so do not expose a shared deployment
to untrusted users. Gemini receives the question and retrieved document text
for answer generation, as well as document text for summaries and
classification.

Sentence Transformers downloads `all-MiniLM-L6-v2` on first use and runs
embedding inference on the app machine. Atlas Vector Search indexes the
384-dimensional `embedding` field and filters by `workspace_id`; the app
creates the `documind_vector_index` automatically. This requires an Atlas
deployment with Vector Search and an account permitted to manage search
indexes. No FAISS or other local vector database is used.

PDF page numbers are preserved. DOCX and TXT are treated as page 1 because
these formats do not store stable pagination. OCR is not included; scanned
PDFs without an embedded text layer will not produce searchable text.

## Tests

Run the unit tests with:

```powershell
python -m unittest discover -s tests
```
