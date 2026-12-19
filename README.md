# DocuMind AI

DocuMind AI is a Streamlit document Q&A and summarization app for PDF, DOCX,
and TXT files. MongoDB Atlas stores documents, chat history, extracted page
text, embeddings, and vectors for Atlas Vector Search. Sentence Transformers
creates embeddings on the app machine; Gemini generates grounded answers,
summaries, and document categories.

## Requirements

- Python 3.10+ for local development, or Docker for deployment
- A MongoDB Atlas cluster that supports Atlas Vector Search
- A MongoDB database user with read/write access and permission to create/list
  search indexes
- A Gemini API key configured as `GOOGLE_API_KEY`

## Local setup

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
Network Access. If a database password contains reserved URL characters,
percent-encode them in the URI. Keep `.env` private; it is excluded from Git.
Never commit API keys, connection strings, or database passwords.

Run locally:

```powershell
streamlit run app.py
```

## Deployment with Docker

The UI and Python application logic are one Streamlit service; you do not need
separate frontend and backend deployments. The `Dockerfile` packages the app,
and `docker-compose.yml` is provided for local container testing.

```powershell
docker compose up --build
```

For an internet deployment, create a Docker-based web service from this GitHub
repository (for example, on Render). Add these variables through the hosting
provider's secret/environment settings:

| Variable | Required | Value |
|---|---|---|
| `GOOGLE_API_KEY` | Yes | Gemini API key |
| `MONGODB_URI` | Yes | MongoDB Atlas connection string |
| `MONGODB_DATABASE` | No | `DocuMindAI` |
| `DOCUMIND_WORKSPACE_ID` | No | `default` |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` |

Do not upload `.env` or put credentials in the Docker image, source code, or
deployment manifest. The container listens on the host-provided `PORT` (or
8501 locally). Allow outbound access to Atlas and configure Atlas Network
Access for the hosting provider's outbound IP. Prefer a fixed egress IP or
private networking; avoid opening the database to all IP addresses.

The first use downloads `all-MiniLM-L6-v2` for local CPU inference. Choose a
host with enough memory for PyTorch and the embedding model (2 GB RAM is a
reasonable minimum) and allow time for the first model download. Document and
vector persistence is in Atlas; the container filesystem is not used as a
database.

## Use

The bundled project PDFs are imported into the configured Atlas workspace on
first launch. Upload PDF, DOCX, or TXT files in the sidebar. Choose **Build /
refresh Atlas vector index** to generate embeddings and store vectors in
MongoDB. Atlas can take a few minutes to build a newly created vector index.

Ask questions in **Ask documents** for answers with document and page
citations. If relevant evidence is not found, the app says so rather than
inventing an answer. When Gemini is unavailable, optional retrieved excerpts
are labelled as extractive fallback and not AI-generated. Use **Summarize** to
summarize a document and **Library** to classify it.

Use **Visual Intelligence** to request a chart, timeline, comparison table,
KPI dashboard, word cloud, flowchart, mind map, or knowledge graph. Choose
**Auto** to let Gemini select a supported format, or select a format manually.
Numeric values and relationships are shown only when backed by retrieved
document excerpts; each visual element includes a source/page citation and its
supporting quote. Word-cloud frequencies are calculated from retrieved text by
the app. If the documents do not provide enough relevant evidence, no chart is
generated.

## Data and privacy

MongoDB Atlas is required. Without a working `MONGODB_URI`, document upload,
chat, summarization, classification, and vector search are unavailable; the
app does not silently fall back to local persistence. Extracted pages and chat
history are stored in the configured workspace. Rebuilding the index saves
embeddings and text chunks in the `document_chunks` collection. Search activity
is stored in `searches`.

The default workspace ID is `default`; choose a different
`DOCUMIND_WORKSPACE_ID` to isolate another workspace. The app does not provide
user authentication or per-user data isolation. Use host-level access control
or only non-sensitive demo documents for a public deployment. Gemini receives
the question and retrieved document text for answer generation, as well as
document text for summaries and classification.

Atlas Vector Search indexes the 384-dimensional `embedding` field and filters
by `workspace_id`; the app creates the `documind_vector_index` automatically.
PDF page numbers are preserved. DOCX and TXT are treated as page 1 because
these formats do not store stable pagination. OCR is not included; scanned
PDFs without an embedded text layer will not produce searchable text.

## Tests

Run the unit tests with:

```powershell
python -m unittest discover -s tests
```
