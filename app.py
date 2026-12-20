import os
from pathlib import Path
import time
import base64
import hashlib
import hmac

import streamlit as st
from streamlit.components.v1 import html as components_html
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

from documind.auth import (
    MAX_PASSWORD_LENGTH,
    MAX_USERNAME_LENGTH,
    authenticate_user,
    validate_password_hash,
)
from documind.documents import DocumentLoadError, Page, load_document
from documind.gemini import GeminiError, GeminiService
from documind.retrieval import (
    AtlasVectorStore,
    SearchResult,
    chunk_pages,
    cited_sources,
    retrieval_count_for_question,
)
from documind.storage import MongoStore, MongoStoreError
from documind.visuals import (
    build_visual_figure,
    evidence_rows,
)

MIN_SIMILARITY = 0.22
DATASET_DIR = Path(__file__).resolve().parent / "dataset"
AUTH_IDLE_TIMEOUT_SECONDS = 8 * 60 * 60
AUTH_QUERY_PARAM = "dm_auth"
AUTH_STORAGE_KEY = "documind_auth_token"

load_dotenv()
st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")


def _base64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _base64url_decode(value: str) -> bytes:
    padded = value + "=" * (-len(value) % 4)
    return base64.b64decode(padded, altchars=b"-_", validate=True)


def create_auth_token(username: str, password_hash: str, now: float) -> str:
    payload = f"{username}.{int(now + AUTH_IDLE_TIMEOUT_SECONDS)}"
    payload_encoded = _base64url_encode(payload.encode("utf-8"))
    signature = hmac.new(
        password_hash.encode("utf-8"),
        payload_encoded.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{payload_encoded}.{_base64url_encode(signature)}"


def validate_auth_token(
    token: str,
    configured_username: str,
    password_hash: str,
    now: float,
) -> bool:
    try:
        payload_encoded, signature_encoded = token.split(".", 1)
        supplied_signature = _base64url_decode(signature_encoded)
        expected_signature = hmac.new(
            password_hash.encode("utf-8"),
            payload_encoded.encode("ascii"),
            hashlib.sha256,
        ).digest()
        if not hmac.compare_digest(supplied_signature, expected_signature):
            return False
        username, expires_at = _base64url_decode(payload_encoded).decode(
            "utf-8"
        ).rsplit(".", 1)
        return (
            hmac.compare_digest(username, configured_username)
            and int(expires_at) > now
        )
    except (ValueError, UnicodeDecodeError):
        return False


def sync_auth_browser(token: str = "") -> None:
    token_json = token.replace("\\", "\\\\").replace('"', '\\"')
    components_html(
        f"""
        <script>
        const key = {AUTH_STORAGE_KEY!r};
        const urlToken = new URLSearchParams(window.location.search).get('dm_auth');
        const storedToken = localStorage.getItem(key);
        const token = {token_json!r};
        if (token) {{
            localStorage.setItem(key, token);
            if (urlToken !== token) {{
                const url = new URL(window.location.href);
                url.searchParams.set('dm_auth', token);
                history.replaceState(null, '', url);
            }}
        }} else if (!urlToken && storedToken) {{
            const url = new URL(window.location.href);
            url.searchParams.set('dm_auth', storedToken);
            history.replaceState(null, '', url);
            location.reload();
        }}
        </script>
        """,
        height=0,
    )


def clear_workspace_session() -> None:
    for key in (
        "auth_authenticated",
        "auth_last_activity",
        "auth_notice",
        "documents",
        "vector_store",
        "chat_history",
        "mongo_config",
        "mongo_store",
        "mongo_error",
        "bundled_dataset_config",
        "show_fallback",
    ):
        st.session_state.pop(key, None)


def require_login() -> None:
    configured_username = get_setting("DOCUMIND_AUTH_USERNAME")
    password_hash = get_setting("DOCUMIND_AUTH_PASSWORD_HASH")
    config_error = ""
    if not configured_username or not password_hash:
        config_error = (
            "Login is not configured. Set DOCUMIND_AUTH_USERNAME and "
            "DOCUMIND_AUTH_PASSWORD_HASH in your environment or Streamlit secrets."
        )
    elif len(configured_username) > MAX_USERNAME_LENGTH:
        config_error = (
            f"DOCUMIND_AUTH_USERNAME must be at most {MAX_USERNAME_LENGTH} characters."
        )
    else:
        try:
            validate_password_hash(password_hash)
        except ValueError:
            config_error = (
                "DOCUMIND_AUTH_PASSWORD_HASH is invalid. Generate a new hash using "
                "`python -m documind.auth`."
            )

    now = time.time()
    if config_error:
        clear_workspace_session()
    elif not st.session_state.get("auth_authenticated"):
        query_token = str(st.query_params.get(AUTH_QUERY_PARAM, "")).strip()
        if query_token and validate_auth_token(
            query_token,
            configured_username,
            password_hash,
            now,
        ):
            st.session_state.auth_authenticated = True
            st.session_state.auth_last_activity = now
            sync_auth_browser(query_token)
    if st.session_state.get("auth_authenticated"):
        last_activity = st.session_state.get("auth_last_activity")
        if (
            isinstance(last_activity, (int, float))
            and not isinstance(last_activity, bool)
            and now - last_activity <= AUTH_IDLE_TIMEOUT_SECONDS
        ):
            st.session_state.auth_last_activity = now
            sync_auth_browser(
                str(st.query_params.get(AUTH_QUERY_PARAM, "")).strip()
            )
            return
        clear_workspace_session()
        st.session_state.auth_notice = "Your session expired. Please sign in again."

    sync_auth_browser("")
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] { display: none; }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stAppViewContainer"] {
            background: #f7f9fc;
        }
        [data-testid="stMain"] .block-container {
            max-width: none;
            width: 100%;
            min-height: 100vh;
            padding: 0;
        }
        [data-testid="stMain"] [data-testid="stVerticalBlock"] {
            gap: 0;
        }
        [data-testid="stAppViewContainer"] > section > div {
            min-height: 100vh;
        }
        [data-testid="stHorizontalBlock"] {
            min-height: 100vh;
            align-items: stretch;
        }
        [data-testid="stHorizontalBlock"] [data-testid="column"]:last-child {
            display: flex;
            align-items: center;
            justify-content: center;
            background: #ffffff;
            padding: 48px clamp(32px, 6vw, 96px);
        }
        .dm-login-hero {
            min-height: 100vh;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: center;
            padding: 64px clamp(48px, 8vw, 120px);
            color: white;
            background:
                radial-gradient(circle at 82% 18%, rgba(91, 128, 255, .65), transparent 24%),
                linear-gradient(145deg, #10182d 0%, #1d2b52 58%, #4263eb 100%);
        }
        .dm-login-hero-mark {
            width: 52px;
            height: 52px;
            display: grid;
            place-items: center;
            border-radius: 14px;
            background: rgba(255,255,255,.14);
            border: 1px solid rgba(255,255,255,.22);
            font-size: 26px;
            font-weight: 800;
            margin-bottom: 28px;
        }
        .dm-login-hero h1 {
            max-width: 620px;
            font-size: clamp(44px, 5vw, 72px);
            line-height: .98;
            letter-spacing: -.045em;
            margin: 0 0 24px;
            color: white;
        }
        .dm-login-hero p {
            max-width: 560px;
            color: #dce4f8;
            font-size: clamp(16px, 1.35vw, 21px);
            line-height: 1.55;
        }
        .dm-login-panel {
            width: min(440px, 100%);
        }
        .dm-login-card {
            background: white;
            border: 1px solid #edf0f5;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(22, 34, 56, .12);
            margin-bottom: 24px;
            padding: 28px 30px;
        }
        .dm-login-brand {
            color: #162238;
            font-size: 28px;
            font-weight: 760;
            letter-spacing: -.04em;
        }
        .dm-login-brand span { color: #4263eb; }
        .dm-login-copy { color: #64748b; font-size: 15px; line-height: 1.5; margin-top: 8px; }
        [data-testid="stHorizontalBlock"] [data-testid="column"]:last-child [data-testid="stForm"] {
            width: 100%;
            border: 0;
            padding: 0;
        }
        [data-testid="stHorizontalBlock"] [data-testid="column"]:last-child label {
            color: #273449;
            font-weight: 650;
        }
        [data-testid="stHorizontalBlock"] [data-testid="column"]:last-child input {
            min-height: 48px;
            border-radius: 10px;
        }
        [data-testid="stHorizontalBlock"] [data-testid="column"]:last-child [data-testid="stFormSubmitButton"] button {
            min-height: 48px;
            border-radius: 10px;
        }
        @media (max-width: 900px) {
            [data-testid="stHorizontalBlock"] { display: block; }
            [data-testid="stHorizontalBlock"] [data-testid="column"]:first-child {
                display: none;
            }
            [data-testid="stHorizontalBlock"] [data-testid="column"]:last-child {
                min-height: 100vh;
                width: 100%;
                padding: 32px 20px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    hero, login = st.columns([1.35, 1], gap=0)
    with hero:
        st.markdown(
            '<div class="dm-login-hero">'
            '<div class="dm-login-hero-mark">D</div>'
            '<h1>Understand every document.</h1>'
            '<p>Search, summarize, visualize, and explore your workspace with '
            'citation-backed document intelligence.</p></div>',
            unsafe_allow_html=True,
        )
    with login:
        st.markdown('<div class="dm-login-panel">', unsafe_allow_html=True)
        st.markdown(
            '<div class="dm-login-card"><div class="dm-login-brand">'
            'DocuMind <span>AI</span></div><div class="dm-login-copy">'
            "Sign in to continue to the protected DocuMind workspace.</div></div>",
            unsafe_allow_html=True,
        )

        if config_error:
            st.error(config_error)
            st.stop()

        notice = st.session_state.pop("auth_notice", "")
        if notice:
            st.warning(notice)
        with st.form("documind_login_form"):
            username = st.text_input("Username", max_chars=MAX_USERNAME_LENGTH)
            password = st.text_input(
                "Password",
                type="password",
                max_chars=MAX_PASSWORD_LENGTH,
            )
            submitted = st.form_submit_button(
                "Sign in",
                type="primary",
                use_container_width=True,
            )
        if submitted:
            if authenticate_user(
                username,
                password,
                configured_username,
                password_hash,
            ):
                st.session_state.auth_authenticated = True
                st.session_state.auth_last_activity = now
                st.query_params[AUTH_QUERY_PARAM] = create_auth_token(
                    configured_username,
                    password_hash,
                    now,
                )
                st.rerun()
            st.error("Incorrect username or password.")
        st.markdown("</div>", unsafe_allow_html=True)
    st.stop()


def get_setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, "")).strip()
    except StreamlitSecretNotFoundError:
        return ""


require_login()


@st.cache_resource(show_spinner=False)
def get_mongo_store(uri: str, database_name: str, workspace_id: str) -> MongoStore:
    return MongoStore(uri, database_name, workspace_id)


st.markdown(
    """
    <style>
    :root {
        --ink: #162238;
        --muted: #64748b;
        --blue: #4263eb;
        --line: #e5eaf2;
        --surface: #ffffff;
    }
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 80% 0%, rgba(66, 99, 235, .07), transparent 34%),
            #f5f7fb;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMain"] .block-container {
        max-width: 1220px;
        padding: 2rem 2.5rem 4rem;
    }
    [data-testid="stSidebar"] {
        background: #111a2b;
        border-right: 1px solid rgba(255,255,255,.07);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stCaption {
        color: #c5cede;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #f7f9ff; }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
        background: rgba(255,255,255,.045);
        border: 1px dashed rgba(190,205,232,.35);
        border-radius: 14px;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section * {
        color: #e6ebf5;
    }
    [data-testid="stSidebar"] .stButton > button {
        background: #4263eb;
        border: 0;
        border-radius: 10px;
        color: white;
        font-weight: 650;
        min-height: 2.75rem;
        transition: background .16s ease, transform .16s ease;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: #5474f3;
        color: white;
        transform: translateY(-1px);
    }
    .dm-brand {
        align-items: center;
        display: flex;
        gap: 11px;
        margin: .25rem 0 2rem;
    }
    .dm-brand-mark {
        align-items: center;
        background: linear-gradient(145deg, #718bff, #4263eb);
        border-radius: 11px;
        box-shadow: 0 7px 22px rgba(66,99,235,.35);
        color: white;
        display: flex;
        font-size: 19px;
        font-weight: 800;
        height: 38px;
        justify-content: center;
        width: 38px;
    }
    .dm-brand-name { color: #f6f8ff; font-size: 17px; font-weight: 750; }
    .dm-brand-name span { color: #9cafff; }
    .dm-sidebar-label {
        color: #8d9ab1;
        font-size: 10px;
        font-weight: 750;
        letter-spacing: .14em;
        margin: 0 0 .45rem;
        text-transform: uppercase;
    }
    .dm-hero {
        background:
            radial-gradient(circle at 88% 16%, rgba(104,132,255,.26), transparent 28%),
            linear-gradient(120deg, #15223a 0%, #202f50 100%);
        border: 1px solid rgba(30,48,82,.12);
        border-radius: 22px;
        box-shadow: 0 18px 44px rgba(26,42,72,.13);
        color: white;
        margin-bottom: 1.15rem;
        overflow: hidden;
        padding: 30px 34px 28px;
        position: relative;
    }
    .dm-eyebrow {
        align-items: center;
        color: #b7c5ff;
        display: flex;
        font-size: 10px;
        font-weight: 750;
        gap: 8px;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .dm-eyebrow-dot {
        background: #8da3ff;
        border-radius: 50%;
        box-shadow: 0 0 12px rgba(141,163,255,.85);
        height: 7px;
        width: 7px;
    }
    .dm-hero h1 {
        color: #fff;
        font-size: clamp(30px, 4vw, 45px);
        letter-spacing: -.045em;
        line-height: 1.12;
        margin: 15px 0 10px;
    }
    .dm-hero h1 span { color: #aab9ff; }
    .dm-hero p {
        color: #c5cfe0;
        font-size: 14px;
        line-height: 1.65;
        margin: 0;
        max-width: 660px;
    }
    .dm-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 21px; }
    .dm-chip {
        background: rgba(255,255,255,.08);
        border: 1px solid rgba(255,255,255,.13);
        border-radius: 999px;
        color: #e0e7f7;
        font-size: 11px;
        padding: 6px 10px;
    }
    .dm-metric {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 15px;
        box-shadow: 0 4px 14px rgba(22,34,56,.035);
        min-height: 87px;
        padding: 15px 17px;
    }
    .dm-metric-label {
        color: var(--muted);
        font-size: 11px;
        font-weight: 600;
        letter-spacing: .02em;
    }
    .dm-metric-value {
        color: var(--ink);
        font-size: 24px;
        font-weight: 760;
        letter-spacing: -.04em;
        line-height: 1.3;
        margin-top: 3px;
    }
    .dm-metric-value small {
        color: #74829a;
        font-size: 11px;
        font-weight: 550;
        letter-spacing: 0;
        margin-left: 5px;
    }
    .dm-section-title {
        color: var(--ink);
        font-size: 20px;
        font-weight: 730;
        letter-spacing: -.025em;
        margin: 5px 0 2px;
    }
    .dm-section-copy { color: var(--muted); font-size: 13px; margin-bottom: 1rem; }
    .dm-empty {
        background: linear-gradient(145deg, #fff, #f8faff);
        border: 1px solid var(--line);
        border-radius: 18px;
        margin: 1rem 0;
        padding: 27px 28px;
    }
    .dm-empty-icon {
        align-items: center;
        background: #edf1ff;
        border-radius: 13px;
        color: #4263eb;
        display: flex;
        font-size: 22px;
        height: 46px;
        justify-content: center;
        margin-bottom: 13px;
        width: 46px;
    }
    .dm-empty h3 { color: var(--ink); font-size: 17px; margin: 0 0 5px; }
    .dm-empty p { color: var(--muted); font-size: 13px; line-height: 1.6; margin: 0; }
    .stTabs [data-baseweb="tab-list"] {
        background: #eaf0f8;
        border: 1px solid #e3e9f2;
        border-radius: 12px;
        gap: 5px;
        padding: 5px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        color: #607087;
        font-size: 13px;
        font-weight: 650;
        height: 39px;
        padding: 0 15px;
    }
    .stTabs [aria-selected="true"] {
        background: white !important;
        box-shadow: 0 2px 6px rgba(22,34,56,.08);
        color: #263a68 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] { background: transparent; }
    [data-testid="stChatMessage"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 14px;
        box-shadow: 0 3px 12px rgba(22,34,56,.035);
        margin: .55rem 0;
        padding: 1rem 1.15rem;
    }
    [data-testid="stChatInput"] {
        background: white;
        border: 1px solid #dfe6f1;
        border-radius: 14px;
        box-shadow: 0 6px 24px rgba(22,34,56,.07);
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #9aabff;
        box-shadow: 0 0 0 3px rgba(66,99,235,.1);
    }
    .stButton > button {
        border-radius: 9px;
        font-weight: 650;
        min-height: 2.55rem;
    }
    [data-testid="stExpander"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 12px;
    }
    @media (max-width: 700px) {
        [data-testid="stMain"] .block-container { padding: 1.1rem 1rem 3rem; }
        .dm-hero { border-radius: 16px; padding: 23px 20px; }
        .dm-hero h1 { font-size: 31px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "documents" not in st.session_state:
    st.session_state.documents = {}
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

mongo_uri = os.getenv("MONGODB_URI", "").strip()
mongo_database = os.getenv("MONGODB_DATABASE", "documind").strip()
mongo_workspace = os.getenv("DOCUMIND_WORKSPACE_ID", "default").strip()
mongo_config = (mongo_uri, mongo_database, mongo_workspace)

if st.session_state.get("mongo_config") != mongo_config:
    st.session_state.mongo_config = mongo_config
    st.session_state.mongo_store = None
    st.session_state.mongo_error = (
        "" if mongo_uri else "MONGODB_URI is required; local-only mode is disabled."
    )
    st.session_state.documents = {}
    st.session_state.vector_store = None
    st.session_state.chat_history = []
    st.session_state.bundled_dataset_config = None
    if mongo_uri:
        try:
            mongo_store = get_mongo_store(
                mongo_uri,
                mongo_database,
                mongo_workspace,
            )
            st.session_state.documents.update(mongo_store.load_documents())
            st.session_state.chat_history = mongo_store.load_chat_history()
            st.session_state.mongo_store = mongo_store
        except MongoStoreError as exc:
            st.session_state.mongo_error = str(exc)


def append_chat_message(message: dict) -> bool:
    mongo_store = st.session_state.mongo_store
    if mongo_store is None:
        return False
    try:
        mongo_store.append_chat_message(message)
    except MongoStoreError as exc:
        st.session_state.mongo_error = str(exc)
        st.session_state.mongo_store = None
        with st.sidebar:
            st.error(f"MongoDB persistence stopped: {exc}")
        return False
    st.session_state.chat_history.append(message)
    return True


if st.session_state.get("bundled_dataset_config") != mongo_config:
    mongo_store = st.session_state.mongo_store
    if mongo_store is not None:
        for dataset_file in sorted(DATASET_DIR.glob("*.pdf")):
            if dataset_file.name in st.session_state.documents:
                continue
            try:
                pages = load_document(dataset_file.name, dataset_file.read_bytes())
                if any(page.text.strip() for page in pages):
                    mongo_store.save_document(dataset_file.name, pages)
                    st.session_state.documents[dataset_file.name] = pages
            except DocumentLoadError:
                continue
            except MongoStoreError as exc:
                st.session_state.mongo_error = str(exc)
                st.session_state.mongo_store = None
                break
    st.session_state.bundled_dataset_config = mongo_config

with st.sidebar:
    st.markdown(
        '<div class="dm-brand"><div class="dm-brand-mark">D</div>'
        '<div class="dm-brand-name">DocuMind <span>AI</span></div></div>',
        unsafe_allow_html=True,
    )
    if st.button("Log out", key="documind_logout", use_container_width=True):
        clear_workspace_session()
        if AUTH_QUERY_PARAM in st.query_params:
            del st.query_params[AUTH_QUERY_PARAM]
        components_html(
            f"""
            <script>
            localStorage.removeItem({AUTH_STORAGE_KEY!r});
            </script>
            """,
            height=0,
        )
        st.rerun()
    st.markdown('<div class="dm-sidebar-label">Workspace</div>', unsafe_allow_html=True)
    if st.session_state.mongo_store is not None:
        st.success("MongoDB connected · documents, chat, and vectors persist")
    elif st.session_state.mongo_error:
        st.error(f"MongoDB required: {st.session_state.mongo_error}")
        if mongo_uri and st.button("Retry MongoDB connection"):
            st.session_state.mongo_config = None
            st.rerun()
    else:
        st.error("MongoDB Atlas is required; local-only mode is disabled.")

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


def create_atlas_vector_store(
    documents: dict[str, list[Page]],
    mongo_store: MongoStore,
) -> tuple[AtlasVectorStore, int]:
    all_chunks = [
        chunk
        for filename, pages in documents.items()
        for chunk in chunk_pages(filename, pages)
    ]
    if not all_chunks:
        raise ValueError("No searchable text was found in the loaded documents.")
    vector_store = AtlasVectorStore(mongo_store)
    chunk_count = vector_store.index(all_chunks)
    return vector_store, chunk_count


def ensure_atlas_vector_store() -> tuple[AtlasVectorStore, int | None]:
    mongo_store = st.session_state.mongo_store
    if mongo_store is None:
        raise MongoStoreError("MongoDB Atlas is required for vector search.")
    if st.session_state.vector_store is not None:
        return st.session_state.vector_store, None

    vector_store = AtlasVectorStore(mongo_store)
    if mongo_store.has_search_chunks():
        st.session_state.vector_store = vector_store
        return vector_store, None

    vector_store, chunk_count = create_atlas_vector_store(
        st.session_state.documents,
        mongo_store,
    )
    st.session_state.vector_store = vector_store
    return vector_store, chunk_count


with st.sidebar:
    st.header("Add documents")
    bundled_count = len(list(DATASET_DIR.glob("*.pdf")))
    st.caption(f"{bundled_count} project PDFs are available in the bundled library.")
    uploads = st.file_uploader(
        "Upload PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        disabled=st.session_state.mongo_store is None,
    )
    if st.button(
        "Add / replace uploaded documents",
        disabled=not uploads or st.session_state.mongo_store is None,
    ):
        loaded = 0
        for upload in uploads or []:
            try:
                pages = load_document(upload.name, upload.getvalue())
                if not any(page.text.strip() for page in pages):
                    st.warning(f"{upload.name}: no text could be extracted.")
                    continue
                mongo_store = st.session_state.mongo_store
                if mongo_store is None:
                    st.error("MongoDB is required to save uploaded documents.")
                    break
                mongo_store.save_document(upload.name, pages)
                st.session_state.documents[upload.name] = pages
                loaded += 1
            except MongoStoreError as exc:
                st.session_state.mongo_error = str(exc)
                st.session_state.mongo_store = None
                st.error(f"MongoDB persistence stopped: {exc}")
                break
            except DocumentLoadError as exc:
                st.error(str(exc))
        if loaded:
            st.session_state.vector_store = None
            st.session_state.chat_history = []
            if st.session_state.mongo_store is not None:
                try:
                    st.session_state.mongo_store.clear_chat_history()
                except MongoStoreError as exc:
                    st.session_state.mongo_error = str(exc)
                    st.session_state.mongo_store = None
                    st.error(f"MongoDB persistence stopped: {exc}")
            st.success(f"Loaded {loaded} document(s).")

    with st.expander("Page information"):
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
        if st.button(
            "Build / refresh Atlas vector index",
            disabled=st.session_state.mongo_store is None,
        ):
            try:
                mongo_store = st.session_state.mongo_store
                if mongo_store is None:
                    raise MongoStoreError("MongoDB Atlas is required for vector search.")
                with st.spinner("Creating embeddings and saving vectors in Atlas…"):
                    vector_store, chunk_count = create_atlas_vector_store(
                        st.session_state.documents,
                        mongo_store,
                    )
                    st.session_state.vector_store = vector_store
                st.session_state.chat_history = []
                if st.session_state.mongo_store is not None:
                    try:
                        st.session_state.mongo_store.clear_chat_history()
                    except MongoStoreError as exc:
                        st.session_state.mongo_error = str(exc)
                        st.session_state.mongo_store = None
                        st.error(f"MongoDB persistence stopped: {exc}")
                st.success(
                    f"Saved {chunk_count} vector(s) in Atlas. "
                    "A newly created Atlas index may take a few minutes to become ready."
                )
            except (MongoStoreError, RuntimeError, ValueError) as exc:
                st.session_state.vector_store = None
                st.error(str(exc))

    if st.session_state.documents and st.button(
        "Clear all documents",
        disabled=st.session_state.mongo_store is None,
    ):
        try:
            mongo_store = st.session_state.mongo_store
            if mongo_store is None:
                raise MongoStoreError("MongoDB Atlas is required to clear the workspace.")
            mongo_store.clear_workspace()
            st.session_state.documents = {}
            st.session_state.vector_store = None
            st.session_state.chat_history = []
            st.rerun()
        except MongoStoreError as exc:
            st.error(str(exc))

document_count = len(st.session_state.documents)
page_count = sum(len(pages) for pages in st.session_state.documents.values())
index_status = "Unavailable"
mongo_store = st.session_state.mongo_store
if mongo_store is not None:
    try:
        if mongo_store.has_search_chunks():
            index_status = (
                "Ready" if mongo_store.vector_index_ready() else "Building"
            )
        else:
            index_status = "Not built"
    except MongoStoreError:
        index_status = "Check Atlas"

st.markdown(
    """
    <section class="dm-hero">
      <div class="dm-eyebrow"><span class="dm-eyebrow-dot"></span> Document intelligence workspace</div>
      <h1>Make every document<br><span>easy to understand.</span></h1>
      <p>Ask questions, get grounded answers with page citations, and turn long files into clear summaries — all from one workspace.</p>
      <div class="dm-chips"><span class="dm-chip">Atlas Vector Search</span><span class="dm-chip">Page-level citations</span><span class="dm-chip">PDF · DOCX · TXT</span></div>
    </section>
    """,
    unsafe_allow_html=True,
)

metric_columns = st.columns(3)
metrics = (
    ("Documents", str(document_count), "in your library"),
    ("Pages", str(page_count), "ready to explore"),
    ("Search index", index_status, "MongoDB Atlas"),
)
for column, (label, value, note) in zip(metric_columns, metrics):
    with column:
        st.markdown(
            f'<div class="dm-metric"><div class="dm-metric-label">{label}</div>'
            f'<div class="dm-metric-value">{value}<small>{note}</small></div></div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height: 1.2rem'></div>", unsafe_allow_html=True)
tabs = st.tabs(
    [
        "💬  Ask documents",
        "📊  Visual Intelligence",
        "✦  Summarize",
        "▤  Library",
    ]
)

with tabs[0]:
    st.markdown(
        '<div class="dm-section-title">Ask your documents</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="dm-section-copy">Responses are grounded in retrieved passages '
        "and include source page references.</div>",
        unsafe_allow_html=True,
    )
    if st.session_state.vector_store is None:
        if st.session_state.documents:
            st.markdown(
                '<div class="dm-empty"><div class="dm-empty-icon">⌕</div>'
                '<h3>Your documents are ready</h3>'
                '<p>Ask a question below. DocuMind will prepare vector embeddings '
                "and save them to MongoDB Atlas automatically.</p></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="dm-empty"><div class="dm-empty-icon">✦</div>'
                '<h3>Start with MongoDB Atlas</h3>'
                '<p>Configure MONGODB_URI to connect your workspace. Documents, '
                "chat, and vector search are stored in Atlas; local-only mode is disabled.</p></div>",
                unsafe_allow_html=True,
            )
    for entry in st.session_state.chat_history:
        with st.chat_message(entry["role"]):
            if entry.get("error"):
                st.error(entry["content"])
                if entry.get("fallback"):
                    st.markdown(entry["fallback"])
            else:
                st.markdown(entry["content"])
                sources = entry.get("sources") or []
                if sources:
                    visible = sources[:2]
                    st.caption(
                        "Sources: "
                        + "; ".join(
                            f"[{source}, p. {page}]"
                            for source, page in visible
                        )
                    )
                    if len(sources) > 2:
                        with st.expander("See more sources"):
                            st.caption(
                                "; ".join(
                                    f"[{source}, p. {page}]"
                                    for source, page in sources[2:]
                                )
                            )

    question = st.chat_input(
        "Ask a question about your documents"
        if st.session_state.documents and st.session_state.mongo_store is not None
        else "Connect MongoDB Atlas and add documents to start asking",
        disabled=(
            not st.session_state.documents
            or st.session_state.mongo_store is None
        ),
    )
    if question:
        if not append_chat_message({"role": "user", "content": question}):
            st.error("Question was not saved; reconnect to MongoDB before continuing.")
            st.stop()
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                if st.session_state.vector_store is None:
                    with st.spinner("Embedding documents and saving vectors to Atlas…"):
                        vector_store, chunk_count = ensure_atlas_vector_store()
                    if chunk_count is not None:
                        st.caption(
                            f"Saved {chunk_count} vectors to Atlas. The first search "
                            "may take a few minutes while the Atlas index builds."
                        )
                vector_store = st.session_state.vector_store
                results = vector_store.search(
                    question, top_k=retrieval_count_for_question(question)
                )
                mongo_store = st.session_state.mongo_store
                if mongo_store is None:
                    raise MongoStoreError("MongoDB connection was lost.")
                mongo_store.save_search(
                    question,
                    [
                        {
                            "source": result.chunk.source,
                            "page_number": result.chunk.page_number,
                            "score": float(result.score),
                            "text": result.chunk.text,
                        }
                        for result in results
                    ],
                )
                relevant = [
                    result for result in results if result.score >= MIN_SIMILARITY
                ]
                if not relevant:
                    response_text = (
                        "I could not find enough information in the uploaded "
                        "documents to answer that."
                    )
                    st.markdown(response_text)
                    append_chat_message(
                        {"role": "assistant", "content": response_text}
                    )
                else:
                    service = GeminiService()
                    with st.spinner("Finding an answer in your documents…"):
                        response_text = service.answer(question, relevant)
                    sources = cited_sources(response_text, relevant)
                    st.markdown(response_text)
                    if sources:
                        visible = sources[:2]
                        st.caption(
                            "Sources: "
                            + "; ".join(
                                f"[{source}, p. {page}]"
                                for source, page in visible
                            )
                        )
                        if len(sources) > 2:
                            with st.expander("See more sources"):
                                st.caption(
                                    "; ".join(
                                        f"[{source}, p. {page}]"
                                        for source, page in sources[2:]
                                    )
                                )
                    append_chat_message(
                        {
                            "role": "assistant",
                            "content": response_text,
                            "sources": sources,
                        }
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
                append_chat_message(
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
                append_chat_message(
                    {"role": "assistant", "content": message, "error": True}
                )

with tabs[1]:
    st.markdown(
        '<div class="dm-section-title">DocuMind Visual Intelligence</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="dm-section-copy">Ask for a visual summary. The selected '
        "format is generated only when retrieved document evidence supports it, "
        "with citations attached to each value or relationship.</div>",
        unsafe_allow_html=True,
    )
    visual_choices = {
        "Auto — choose for me": "auto",
        "Bar chart": "bar",
        "Pie chart": "pie",
        "Donut chart": "donut",
        "Line chart": "line",
        "Timeline": "timeline",
        "Flowchart": "flowchart",
        "Mind map": "mind_map",
        "Comparison table": "comparison_table",
        "KPI dashboard": "kpi",
        "Word cloud": "word_cloud",
        "Knowledge graph": "knowledge_graph",
    }
    with st.form("visual_intelligence_form"):
        visual_question = st.text_input(
            "What would you like to visualize?",
            placeholder="Show the dates and activities in the hackathon schedule",
            disabled=(
                not st.session_state.documents
                or st.session_state.mongo_store is None
            ),
        )
        selected_visual = st.selectbox(
            "Visualization type",
            list(visual_choices),
            disabled=st.session_state.mongo_store is None,
        )
        submitted_visual = st.form_submit_button(
            "Generate visualization",
            type="primary",
            disabled=(
                not st.session_state.documents
                or st.session_state.mongo_store is None
            ),
        )

    if submitted_visual:
        if not visual_question.strip():
            st.warning("Enter a question about information in your documents.")
        else:
            try:
                with st.spinner("Searching documents and preparing visual data…"):
                    vector_store, chunk_count = ensure_atlas_vector_store()
                    if chunk_count is not None:
                        st.caption(
                            f"Indexed {chunk_count} document chunks in Atlas. "
                            "A new vector index may need a few minutes to finish building."
                        )
                    results = vector_store.search(visual_question, top_k=10)
                relevant = [
                    result for result in results if result.score >= MIN_SIMILARITY
                ]
                if not relevant:
                    st.info(
                        "I could not find enough relevant document evidence to create "
                        "a visualization."
                    )
                else:
                    with st.spinner("Extracting cited visual data with Gemini…"):
                        analysis = GeminiService().visualize(
                            visual_question,
                            relevant,
                            preferred_type=visual_choices[selected_visual],
                        )
                    st.markdown(analysis.answer)
                    if analysis.visualization.kind == "none":
                        st.info(
                            "No chart was generated because the retrieved passages "
                            "did not support a reliable visual."
                        )
                    elif analysis.visualization.kind == "comparison_table":
                        table_rows = [
                            {
                                "Aspect": item.label,
                                "Finding": item.value,
                                "Sources": "; ".join(
                                    citation.format()
                                    for citation in item.citations
                                ),
                            }
                            for item in analysis.visualization.items
                        ]
                        st.dataframe(table_rows, use_container_width=True, hide_index=True)
                    elif analysis.visualization.kind == "kpi":
                        columns = st.columns(
                            min(4, len(analysis.visualization.items))
                        )
                        for index, item in enumerate(analysis.visualization.items):
                            with columns[index % len(columns)]:
                                st.metric(item.label, f"{float(item.value):g}")
                                st.caption(
                                    "; ".join(
                                        citation.format()
                                        for citation in item.citations
                                    )
                                )
                    else:
                        if analysis.visualization.kind == "word_cloud":
                            st.caption(
                                "Term frequency is counted from retrieved passages; "
                                "citations show where each term appears."
                            )
                        figure = build_visual_figure(analysis.visualization)
                        if figure is not None:
                            st.plotly_chart(
                                figure,
                                use_container_width=True,
                                config={"displaylogo": False},
                            )

                    rows = evidence_rows(analysis.visualization)
                    if rows:
                        with st.expander("Evidence for each visual element"):
                            st.dataframe(
                                rows,
                                use_container_width=True,
                                hide_index=True,
                            )
                    st.caption(format_sources(relevant))
                    try:
                        mongo_store = st.session_state.mongo_store
                        if mongo_store is not None:
                            mongo_store.save_search(
                                visual_question,
                                [
                                    {
                                        "source": result.chunk.source,
                                        "page_number": result.chunk.page_number,
                                        "score": float(result.score),
                                        "text": result.chunk.text,
                                    }
                                    for result in results
                                ],
                                answer=analysis.answer,
                            )
                    except MongoStoreError as exc:
                        st.warning(f"Visual generated, but search history was not saved: {exc}")
            except (GeminiError, MongoStoreError, RuntimeError, ValueError) as exc:
                st.error(str(exc))

with tabs[2]:
    st.markdown(
        '<div class="dm-section-title">Document summaries</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="dm-section-copy">Turn lengthy documents into clear, focused '
        "summaries while preserving the original meaning.</div>",
        unsafe_allow_html=True,
    )
    if not st.session_state.documents:
        st.markdown(
            '<div class="dm-empty"><div class="dm-empty-icon">✦</div>'
            '<h3>No documents to summarize yet</h3>'
            '<p>Upload a document from the sidebar and it will appear here.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        selected = st.selectbox("Choose a document", list(st.session_state.documents))
        if st.button(
            "Generate summary",
            type="primary",
            disabled=st.session_state.mongo_store is None,
        ):
            pages: list[Page] = st.session_state.documents[selected]
            try:
                with st.spinner("Generating document summary…"):
                    summary = GeminiService().summarize(pages)
                st.markdown(summary)
            except GeminiError as exc:
                st.error(str(exc))
            except ValueError as exc:
                st.error(str(exc))

with tabs[3]:
    st.markdown(
        '<div class="dm-section-title">Your document library</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="dm-section-copy">Review extracted pages and classify each '
        "document by its main topic.</div>",
        unsafe_allow_html=True,
    )
    if not st.session_state.documents:
        st.markdown(
            '<div class="dm-empty"><div class="dm-empty-icon">▤</div>'
            '<h3>Your library is empty</h3>'
            '<p>Add documents from the sidebar to see them listed here.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        for filename, pages in st.session_state.documents.items():
            with st.expander(filename):
                extracted_pages = sum(bool(page.text.strip()) for page in pages)
                st.write(
                    f"{len(pages)} page(s) · {extracted_pages} page(s) with text"
                )
                if st.button(
                    "Classify document",
                    key=f"classify-{filename}",
                    disabled=st.session_state.mongo_store is None,
                ):
                    try:
                        with st.spinner("Classifying document…"):
                            category = GeminiService().classify(pages)
                        st.success(f"Category: {category}")
                    except GeminiError as exc:
                        st.error(str(exc))
                    except ValueError as exc:
                        st.error(str(exc))
