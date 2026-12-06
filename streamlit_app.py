"""
streamlit_app.py
Single-app version of the Intelligent Document Assistant for
Streamlit Community Cloud.

Streamlit Cloud can only host the Streamlit process, so instead of calling the
FastAPI backend over HTTP (frontend/app.py), this file imports the SAME backend
modules (database, models, auth, upload, rag, chat) and calls them directly.
No backend code is changed. The FastAPI + Streamlit version still works
locally exactly as before.
"""

import html
import io
import os
import secrets
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Intelligent Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Make the backend modules importable ----------
# The backend modules use bare imports (`import models`) and relative paths
# (uploads/, vectorstore/, the SQLite file), so we put backend/ on sys.path and
# run from inside it, exactly as `uvicorn api:app` does locally.
BACKEND_DIR = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))
os.chdir(BACKEND_DIR)

# ---------- Secrets -> environment (must happen before importing backend) ----------
try:
    os.environ.setdefault("GOOGLE_API_KEY", st.secrets["GOOGLE_API_KEY"])
except Exception:
    pass  # chat will show a clear error if the key is missing
# Streamlit Cloud's free tier can't comfortably run torch, so embeddings come
# from the Gemini API here (rag.py reads this switch; local default is unchanged).
os.environ.setdefault("EMBEDDING_PROVIDER", "gemini")
# auth.py requires JWT_SECRET_KEY to exist. In this single-app version there are
# no JWTs (login is kept in Streamlit's session), so a random value is enough.
os.environ.setdefault("JWT_SECRET_KEY", secrets.token_urlsafe(32))

from fastapi import HTTPException  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from database import Base, SessionLocal, engine  # noqa: E402
import auth  # noqa: E402
import chat as chat_module  # noqa: E402
import models  # noqa: E402
import rag  # noqa: E402
import schemas  # noqa: E402
import upload as upload_module  # noqa: E402


@st.cache_resource
def init_db() -> bool:
    Base.metadata.create_all(bind=engine)
    return True


# ============================================================
# Data layer: the same logic as api.py, called directly
# ============================================================

def signup(username: str, email: str, password: str) -> str | None:
    """Returns an error message, or None on success."""
    if not username.strip() or not password:
        return "Username and password are required."
    try:
        payload = schemas.UserSignup(username=username.strip(), email=email.strip(), password=password)
    except ValidationError:
        return "Please enter a valid email address."

    with SessionLocal() as db:
        existing = (
            db.query(models.User)
            .filter((models.User.username == payload.username) | (models.User.email == payload.email))
            .first()
        )
        if existing:
            return "Username or email already registered"
        db.add(
            models.User(
                username=payload.username,
                email=payload.email,
                hashed_password=auth.hash_password(payload.password),
            )
        )
        db.commit()
    return None


def login(username: str, password: str):
    """Returns (user_id, error)."""
    with SessionLocal() as db:
        user = db.query(models.User).filter(models.User.username == username).first()
        if not user or not auth.verify_password(password, user.hashed_password):
            return None, "Incorrect username or password"
        return user.id, None


class _UploadAdapter:
    """Makes a Streamlit upload look like the FastAPI UploadFile upload.py expects."""

    def __init__(self, name: str, data: bytes):
        self.filename = name
        self.file = io.BytesIO(data)


def upload_document(uploaded_file, user_id: int):
    """Returns (doc_id, filename, error)."""
    try:
        adapter = _UploadAdapter(uploaded_file.name, uploaded_file.getvalue())
        filepath = upload_module.save_upload_file(adapter, user_id)
        text = upload_module.extract_text(filepath)
    except HTTPException as e:
        return None, None, e.detail

    with SessionLocal() as db:
        doc = models.Document(
            filename=uploaded_file.name, filepath=filepath, vectorstore_path="", owner_id=user_id
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        try:
            doc.vectorstore_path = rag.build_vectorstore(doc.id, text)
        except Exception as e:
            db.delete(doc)
            db.commit()
            return None, None, f"Failed to build vector index: {e}"
        db.commit()
        return doc.id, uploaded_file.name, None


def list_documents(user_id: int) -> list[dict]:
    with SessionLocal() as db:
        rows = db.query(models.Document).filter(models.Document.owner_id == user_id).all()
        return [{"id": d.id, "filename": d.filename} for d in rows]


def get_history(user_id: int, doc_id: int) -> list[dict]:
    with SessionLocal() as db:
        rows = (
            db.query(models.ChatHistory)
            .filter(models.ChatHistory.document_id == doc_id, models.ChatHistory.user_id == user_id)
            .order_by(models.ChatHistory.timestamp.asc())
            .all()
        )
        return [{"id": h.id, "question": h.question, "answer": h.answer} for h in rows]


def ask(user_id: int, doc_id: int, question: str):
    """Returns (answer, error). Only answers for documents the user owns."""
    with SessionLocal() as db:
        doc = (
            db.query(models.Document)
            .filter(models.Document.id == doc_id, models.Document.owner_id == user_id)
            .first()
        )
        if not doc:
            return None, "Document not found"
        if not doc.vectorstore_path:
            return None, "This document has no index yet"
        vectorstore_path = doc.vectorstore_path

    try:
        answer = chat_module.answer_question(vectorstore_path, question)
    except Exception as e:
        return None, f"Chat generation failed: {e}"

    with SessionLocal() as db:
        db.add(models.ChatHistory(user_id=user_id, document_id=doc_id, question=question, answer=answer))
        db.commit()
    return answer, None


def delete_history_entry(user_id: int, entry_id: int) -> None:
    with SessionLocal() as db:
        entry = (
            db.query(models.ChatHistory)
            .filter(models.ChatHistory.id == entry_id, models.ChatHistory.user_id == user_id)
            .first()
        )
        if entry:
            db.delete(entry)
            db.commit()


# ============================================================
# UI: chat-app layout (sidebar with documents + account card, chat on the right)
# Only the look changed. The data layer above, the prompt and the model are untouched.
# ============================================================

MODEL_LABEL = "Gemini 2.5 Flash"  # display only; the model itself is set in backend/chat.py

CSS = """
/* ---------- page ---------- */
footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 1000px; margin-left: auto; margin-right: auto;
    padding-top: 1.4rem; padding-bottom: 6rem;
}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,0.07); }
.st-key-sb_inner { min-height: calc(100vh - 6rem); gap: 0.55rem; }
/* push the account card to the bottom of the sidebar */
.st-key-sb_inner > .st-key-profile,
.st-key-sb_inner > :has(.st-key-profile) { margin-top: auto; }

.brand { display: flex; align-items: center; gap: 0.6rem; padding: 0.1rem 0.1rem 0.3rem; }
.brand .logo {
    width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
    font-weight: 800; font-size: 0.8rem; color: #fff;
    background: conic-gradient(from 210deg, #7c5cff, #19c3a6, #ffb347, #7c5cff);
}
.brand .name { font-weight: 700; font-size: 1.02rem; }
.brand .tag {
    font-size: 0.66rem; padding: 0.1rem 0.45rem; border-radius: 999px;
    background: rgba(108,140,255,0.15); color: #9db4ff; border: 1px solid rgba(108,140,255,0.3);
}
.sec {
    font-size: 0.7rem; letter-spacing: 0.09em; text-transform: uppercase;
    color: #8d99b5; font-weight: 600; margin: 0.9rem 0 0.1rem;
}
.hint { font-size: 0.82rem; color: #8d99b5; line-height: 1.4; }
.lockbox {
    border: 1.5px dashed rgba(255,255,255,0.2); border-radius: 12px; padding: 0.9rem;
    color: #9aa6c0; font-size: 0.85rem; text-align: center;
}

[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    width: 100%; justify-content: flex-start; text-align: left; border-radius: 10px;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.10);
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: rgba(108,140,255,0.18); border: 1px solid rgba(108,140,255,0.55); color: #e6eaf2;
}
[data-testid="stSidebar"] button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed rgba(255,255,255,0.22); background: rgba(255,255,255,0.02); border-radius: 12px;
}

/* account card (bottom-left) */
.st-key-profile {
    background: rgba(255,255,255,0.045); border: 1px solid rgba(255,255,255,0.10);
    border-radius: 14px; padding: 0.7rem 0.75rem; gap: 0.5rem;
}
.st-key-profile [data-testid="stBaseButton-secondary"] { justify-content: center; }
.profile-row { display: flex; align-items: center; gap: 0.7rem; }
.profile-name { font-weight: 600; font-size: 0.95rem; line-height: 1.15; }
.profile-sub { font-size: 0.72rem; color: #7ee3c6; }
.profile-sub.guest { color: #9aa6c0; }

/* avatars */
.avatar {
    width: 38px; height: 38px; border-radius: 50%; display: grid; place-items: center;
    font-weight: 700; flex: 0 0 auto; color: #fff;
}
.avatar.user  { background: linear-gradient(135deg, #6c8cff, #a06cff); }
.avatar.guest { background: rgba(255,255,255,0.12); }
.avatar.ai    { background: conic-gradient(from 210deg, #7c5cff, #19c3a6, #ffb347, #7c5cff); font-size: 0.78rem; }

/* ---------- top bar ---------- */
.topbar {
    display: flex; justify-content: space-between; align-items: center; gap: 1rem;
    padding: 0.1rem 0 0.9rem; margin-bottom: 1.1rem; border-bottom: 1px solid rgba(255,255,255,0.07);
}
.topbar .title { font-weight: 600; font-size: 1.05rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pill {
    font-size: 0.78rem; padding: 0.3rem 0.7rem; border-radius: 999px; margin-left: 0.4rem; white-space: nowrap;
    border: 1px solid rgba(255,255,255,0.14); background: rgba(255,255,255,0.04); color: #cdd6ea;
}
.pill.ok { color: #7ee3c6; border-color: rgba(60,200,160,0.4); background: rgba(60,200,160,0.08); }

/* ---------- messages: you on the left, the AI on the right ---------- */
[class*="st-key-umsg_"] {
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.11);
    border-radius: 16px; padding: 0.75rem 1rem;
}
[class*="st-key-amsg_"] {
    background: linear-gradient(180deg, rgba(40,60,120,0.40), rgba(28,42,88,0.40));
    border: 1px solid rgba(110,140,255,0.28); border-radius: 16px; padding: 0.85rem 1.1rem;
}
[class*="st-key-umsg_"] p, [class*="st-key-amsg_"] p { margin-bottom: 0.4rem; }
[class*="st-key-umsg_"] p:last-child, [class*="st-key-amsg_"] p:last-child { margin-bottom: 0; }

/* ---------- landing / auth ---------- */
.hero { text-align: center; padding: 2.2rem 0 1rem; }
.hero h1 { font-size: 2.1rem; margin-bottom: 0.4rem; }
.hero p { color: #9aa6c0; font-size: 1.02rem; margin: 0; }
.st-key-authcard {
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px; padding: 1.3rem 1.4rem;
}

/* ---------- chat box ---------- */
[data-testid="stChatInput"] { border-radius: 28px; border: 1px solid rgba(110,140,255,0.35); }
"""


def initial_of(name: str) -> str:
    return (name or "?").strip()[:1].upper() or "?"


def avatar_html(kind: str, label: str = "") -> str:
    return f'<div class="avatar {kind}">{html.escape(label)}</div>'


def brand_html() -> str:
    return (
        '<div class="brand"><div class="logo">AI</div>'
        '<div class="name">Document Assistant</div><span class="tag">RAG</span></div>'
    )


# ----- small callbacks -----
def set_auth_mode(mode: str) -> None:
    st.session_state.auth_mode = mode


def new_chat() -> None:
    st.session_state.selected_doc_id = None


def select_doc(doc_id: int) -> None:
    st.session_state.selected_doc_id = doc_id


def log_out() -> None:
    st.session_state.user_id = None
    st.session_state.username = None
    st.session_state.selected_doc_id = None
    st.session_state.auth_mode = "login"


# ----- chat rows -----
USER_COLS = [0.7, 9, 3]  # avatar | message | empty space   -> you on the LEFT
AI_COLS = [3, 9, 0.7]    # empty space | message | avatar   -> the AI on the RIGHT


def user_row(key: str, text: str, name: str) -> None:
    c_av, c_msg, _ = st.columns(USER_COLS, vertical_alignment="top")
    with c_av:
        st.markdown(avatar_html("user", initial_of(name)), unsafe_allow_html=True)
    with c_msg:
        with st.container(key=f"umsg_{key}"):
            st.markdown(text)


def ai_row_open(key: str):
    """Returns the (message column, avatar column) for an AI message."""
    _, c_msg, c_av = st.columns(AI_COLS, vertical_alignment="top")
    with c_av:
        st.markdown(avatar_html("ai", "AI"), unsafe_allow_html=True)
    return c_msg


# ----- screens -----
def sidebar_guest() -> None:
    with st.sidebar:
        with st.container(key="sb_inner"):
            st.markdown(brand_html(), unsafe_allow_html=True)
            st.markdown('<div class="sec">Knowledge base</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="lockbox">🔒 Log in to upload documents and chat with them.</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="profile"):
                st.markdown(
                    '<div class="profile-row">' + avatar_html("guest", "G")
                    + '<div><div class="profile-name">Guest</div>'
                    '<div class="profile-sub guest">Not signed in</div></div></div>',
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2)
                c1.button("Log in", key="sb_login", use_container_width=True,
                          on_click=set_auth_mode, args=("login",))
                c2.button("Sign up", key="sb_signup", use_container_width=True,
                          on_click=set_auth_mode, args=("signup",))


def guest_page() -> None:
    sidebar_guest()
    st.markdown(
        '<div class="hero"><h1>📄 Intelligent Document Assistant</h1>'
        "<p>Upload a document, then ask questions about it. "
        "Answers come only from what you uploaded.</p></div>",
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 1.6, 1])
    with mid:
        with st.container(key="authcard"):
            mode = st.session_state.auth_mode
            if mode == "login":
                st.subheader("Welcome back")
                with st.form("login_form"):
                    username = st.text_input("Username", key="login_username")
                    password = st.text_input("Password", type="password", key="login_password")
                    submitted = st.form_submit_button("Log in", use_container_width=True)
                if submitted:
                    user_id, err = login(username, password)
                    if err:
                        st.error(err)
                    else:
                        st.session_state.user_id = user_id
                        st.session_state.username = username
                        st.rerun()
                st.button("New here? Create an account", key="to_signup", type="tertiary",
                          on_click=set_auth_mode, args=("signup",))
            else:
                st.subheader("Create your account")
                with st.form("signup_form"):
                    username = st.text_input("Username", key="signup_username")
                    email = st.text_input("Email", key="signup_email")
                    password = st.text_input("Password", type="password", key="signup_password")
                    submitted = st.form_submit_button("Create account", use_container_width=True)
                if submitted:
                    err = signup(username, email, password)
                    if err:
                        st.error(err)
                    else:
                        st.success("Account created! Now log in.")
                st.button("Already have an account? Log in", key="to_login", type="tertiary",
                          on_click=set_auth_mode, args=("login",))
        st.caption(
            "Demo note: this free deployment resets its data (accounts and documents) "
            "whenever the app restarts. Please don't upload sensitive documents."
        )


def sidebar_user(user_id: int, docs: list[dict]) -> None:
    name = st.session_state.username
    with st.sidebar:
        with st.container(key="sb_inner"):
            st.markdown(brand_html(), unsafe_allow_html=True)
            st.button("＋  New chat", key="new_chat", use_container_width=True, on_click=new_chat)

            st.markdown('<div class="sec">Knowledge base</div>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Upload PDF / DOCX / TXT",
                type=["pdf", "docx", "txt"],
                key=f"uploader_{st.session_state.uploader_n}",
                label_visibility="collapsed",
            )
            if uploaded_file is not None and st.button("Upload & index", key="do_upload", use_container_width=True):
                with st.spinner("Extracting text and building the search index... the first upload can take a minute."):
                    doc_id, filename, err = upload_document(uploaded_file, user_id)
                if err:
                    st.error(err)
                else:
                    st.session_state.selected_doc_id = doc_id
                    st.session_state.uploader_n += 1  # clears the file box
                    st.rerun()

            st.markdown('<div class="sec">Your documents</div>', unsafe_allow_html=True)
            if not docs:
                st.markdown('<div class="hint">No documents yet. Upload one above.</div>', unsafe_allow_html=True)
            for doc in docs:
                selected = doc["id"] == st.session_state.selected_doc_id
                st.button(
                    f"📄 {doc['filename']}",
                    key=f"doc_{doc['id']}",
                    use_container_width=True,
                    type="primary" if selected else "secondary",
                    help=doc["filename"],
                    on_click=select_doc,
                    args=(doc["id"],),
                )

            with st.container(key="profile"):
                st.markdown(
                    '<div class="profile-row">' + avatar_html("user", initial_of(name))
                    + f'<div><div class="profile-name">{html.escape(name)}</div>'
                    '<div class="profile-sub">● Signed in</div></div></div>',
                    unsafe_allow_html=True,
                )
                st.button("Log out", key="log_out", use_container_width=True, on_click=log_out)


def chat_page(user_id: int, docs: list[dict]) -> None:
    name = st.session_state.username
    doc_id = st.session_state.selected_doc_id

    if doc_id is None:
        st.markdown(
            '<div class="hero"><h1>What would you like to know?</h1>'
            "<p>Upload a document or pick one from the sidebar to start chatting.</p></div>",
            unsafe_allow_html=True,
        )
        return

    selected_doc = next((d for d in docs if d["id"] == doc_id), None)
    if selected_doc is None:
        st.session_state.selected_doc_id = None
        st.rerun()

    st.markdown(
        f'<div class="topbar"><div class="title">📄 {html.escape(selected_doc["filename"])}</div>'
        f'<div><span class="pill">Model: {MODEL_LABEL}</span>'
        '<span class="pill ok">● Signed in</span></div></div>',
        unsafe_allow_html=True,
    )

    history = get_history(user_id, doc_id)
    if not history:
        st.markdown('<div class="hint">Ask a question about this document below.</div>', unsafe_allow_html=True)

    for entry in history:
        user_row(str(entry["id"]), entry["question"], name)
        c_msg = ai_row_open(str(entry["id"]))
        with c_msg:
            with st.container(key=f"amsg_{entry['id']}"):
                st.markdown(entry["answer"])
                if st.button("🗑️ Delete", key=f"del_{entry['id']}", type="tertiary"):
                    delete_history_entry(user_id, entry["id"])
                    st.rerun()

    question = st.chat_input("Ask a question about this document...")
    if question:
        user_row("pending", question, name)
        c_msg = ai_row_open("pending")
        with c_msg:
            with st.spinner("Thinking..."):
                answer, err = ask(user_id, doc_id, question)
            if err:
                st.error(err)
        if not err:
            st.rerun()  # reload from history so the new exchange shows up


def run() -> None:
    defaults = {
        "user_id": None,
        "username": None,
        "selected_doc_id": None,
        "auth_mode": "login",
        "uploader_n": 0,
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default

    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    init_db()

    if st.session_state.user_id is None:
        guest_page()
        return

    user_id = st.session_state.user_id
    docs = list_documents(user_id)
    sidebar_user(user_id, docs)
    chat_page(user_id, docs)


if __name__ == "__main__":
    run()
