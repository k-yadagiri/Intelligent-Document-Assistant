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

import io
import os
import secrets
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Intelligent Document Assistant", page_icon="📄", layout="wide")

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
# UI (same layout as frontend/app.py)
# ============================================================

def login_signup_screen():
    st.title("📄 Intelligent Document Assistant")
    st.caption("Upload a document, then ask questions about it - answers come only from what you uploaded.")
    st.info(
        "Demo note: this free deployment resets its data (accounts and documents) "
        "whenever the app restarts. Please don't upload sensitive documents."
    )

    tab_login, tab_signup = st.tabs(["Login", "Sign up"])

    with tab_login:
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

    with tab_signup:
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
                st.success("Account created! Please log in.")


def main_app():
    user_id = st.session_state.user_id

    with st.sidebar:
        st.markdown(f"**Logged in as:** {st.session_state.username}")
        if st.button("Log out", use_container_width=True):
            st.session_state.user_id = None
            st.session_state.username = None
            st.session_state.selected_doc_id = None
            st.rerun()

        st.divider()
        st.subheader("Upload a document")
        uploaded_file = st.file_uploader("PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
        if uploaded_file is not None and st.button("Upload & index", use_container_width=True):
            with st.spinner("Extracting text and building the search index... the first upload loads the embedding model and can take a minute."):
                doc_id, filename, err = upload_document(uploaded_file, user_id)
            if err:
                st.error(err)
            else:
                st.success(f"Indexed: {filename}")
                st.session_state.selected_doc_id = doc_id
                st.rerun()

        st.divider()
        st.subheader("Your documents")
        docs = list_documents(user_id)
        if not docs:
            st.info("No documents yet - upload one above.")
        else:
            for doc in docs:
                if st.button(f"📄 {doc['filename']}", key=f"doc_{doc['id']}", use_container_width=True):
                    st.session_state.selected_doc_id = doc["id"]
                    st.rerun()

    if st.session_state.selected_doc_id is None:
        st.title("📄 Intelligent Document Assistant")
        st.info("Upload a document or select one from the sidebar to start chatting.")
        return

    doc_id = st.session_state.selected_doc_id
    selected_doc = next((d for d in docs if d["id"] == doc_id), None)
    if selected_doc is None:
        st.session_state.selected_doc_id = None
        st.rerun()
    st.title(f"💬 Chat — {selected_doc['filename']}")

    for entry in get_history(user_id, doc_id):
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            st.write(entry["answer"])
            if st.button("🗑️ Delete this exchange", key=f"del_{entry['id']}"):
                delete_history_entry(user_id, entry["id"])
                st.rerun()

    question = st.chat_input("Ask a question about this document...")
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, err = ask(user_id, doc_id, question)
            if err:
                st.error(err)
            else:
                st.write(answer)
                st.rerun()


def run():
    for key, default in (("user_id", None), ("username", None), ("selected_doc_id", None)):
        if key not in st.session_state:
            st.session_state[key] = default
    init_db()
    if st.session_state.user_id is None:
        login_signup_screen()
    else:
        main_app()


if __name__ == "__main__":
    run()
