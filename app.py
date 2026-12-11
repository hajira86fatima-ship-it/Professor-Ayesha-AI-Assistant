# -*- coding: utf-8 -*-
"""Professor Ayesha's AI Teaching Assistant - Streamlit Community Cloud version.

Needs in the same repo folder:
  - app.py
  - requirements.txt
  - chunk_metadata.json   (list of {"subject", "file", "page", "text"})

Needs in Streamlit secrets:
  GEMINI_API_KEY = "your-key"
  GEMINI_MODEL   = "gemini-3.5-flash-lite"   # optional
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
from google import genai
from sentence_transformers import SentenceTransformer

SUBJECTS = ["VR", "IoT", "Deep Learning"]
METADATA_FILE = Path(__file__).parent / "chunk_metadata.json"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_LLM = "gemini-3.5-flash-lite"

st.set_page_config(
    page_title="Professor Ayesha's AI Teaching Assistant",
    page_icon="🎓",
    layout="centered",
)

st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        background: linear-gradient(120deg, #101d3a, #263e68);
        padding: 28px;
        border-radius: 16px;
        margin-bottom: 18px;
    }
    .main-title h1 { color: white; font-size: 30px; margin: 0 0 6px 0; padding: 0; }
    .main-title p { color: #e5c982; font-size: 16px; margin: 2px 0; }
    div.stButton > button[kind="primary"] {
        background: #b38b3f; color: white; border: none;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #9a762f; color: white; border: none;
    }
    footer { visibility: hidden; }
    </style>
    <div class="main-title">
        <h1>Professor Ayesha's AI Teaching Assistant</h1>
        <p>Your Smart Learning Companion | B.Tech &amp; M.Tech</p>
        <p>Learn • Practice • Understand</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------- Loading (cached, runs once) ----------
@st.cache_resource(show_spinner="Study material load ho raha hai...")
def load_knowledge_base():
    if not METADATA_FILE.exists():
        return None

    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = model.encode(
        [item["text"] for item in metadata],
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=32,
    ).astype("float32")

    subject_positions = {
        s: [i for i, item in enumerate(metadata) if item.get("subject") == s]
        for s in SUBJECTS
    }
    return {
        "metadata": metadata,
        "model": model,
        "embeddings": embeddings,
        "positions": subject_positions,
    }


@st.cache_resource
def get_client():
    api_key = st.secrets.get("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


kb = load_knowledge_base()
client = get_client()
LLM_MODEL = st.secrets.get("GEMINI_MODEL", DEFAULT_LLM)

if kb is None:
    st.error(
        "`chunk_metadata.json` file nahi mili. Ise `app.py` ke saath "
        "GitHub repo ke root folder mein upload karein."
    )
    st.stop()

if client is None:
    st.error(
        "Gemini API key nahi mili. Streamlit Cloud mein App settings → "
        "Secrets mein `GEMINI_API_KEY = \"...\"` add karein."
    )
    st.stop()


# ---------- Core logic ----------
def retrieve(subject, query, k):
    positions = kb["positions"].get(subject, [])
    if not positions:
        return []

    q = kb["model"].encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")[0]

    scores = kb["embeddings"][positions] @ q
    top = np.argsort(-scores)[:k]
    return [kb["metadata"][positions[int(i)]] for i in top]


def format_context(items, with_source=True):
    parts = []
    for item in items:
        page = item.get("page")
        page_text = page if page is not None else "N/A (Word document)"
        if with_source:
            parts.append(
                f"File: {item['file']}\nPage: {page_text}\nText: {item['text']}"
            )
        else:
            parts.append(item["text"])
    return "\n\n".join(parts)


def ask_gemini(prompt):
    try:
        response = client.models.generate_content(model=LLM_MODEL, contents=prompt)
        return response.text or "Koi jawab nahi mila. Dobara try karein."
    except Exception as e:
        return f"⚠️ Gemini se jawab lene mein error aaya: {e}"


def answer_question(subject, question):
    items = retrieve(subject, question, k=3)
    if not items:
        return "Is subject ke liye study material nahi mila."
    prompt = f"""
You are Professor Ayesha's AI Teaching Assistant.
Selected Subject: {subject}

Answer using ONLY the study material below.
If the answer is missing, say:
Sorry, this information is not available in the uploaded material.

Include the file name and page number.

Study Material:
{format_context(items)}

Question: {question}
"""
    return ask_gemini(prompt)


def make_mcqs(subject, topic):
    items = retrieve(subject, topic, k=5)
    if not items:
        return "Is subject ke liye study material nahi mila."
    prompt = f"""
Create 5 multiple-choice questions about {topic}
using ONLY this study material.

Subject: {subject}

Include:
- Four options (A, B, C, D)
- Correct answer
- Short explanation

Study Material:
{format_context(items, with_source=False)}
"""
    return ask_gemini(prompt)


def make_summary(subject, topic):
    items = retrieve(subject, topic, k=5)
    if not items:
        return "Is subject ke liye study material nahi mila."
    prompt = f"""
Create a simple and easy-to-understand chapter summary
about: {topic}

Subject: {subject}

Use ONLY the study material below.
Include important points and key concepts.
Mention the source filename and page numbers.
If information is missing, say it is not available.

Study Material:
{format_context(items)}
"""
    return ask_gemini(prompt)


# ---------- UI ----------
st.markdown("### Welcome to Your Learning Dashboard")
st.write("Select a subject and use AI-powered tools to learn from your study materials.")

tab_ask, tab_mcq, tab_summary = st.tabs(
    ["📚 Ask Questions", "📝 Generate MCQs", "📖 Chapter Summary"]
)

with tab_ask:
    st.markdown("#### Ask Your Study Questions")
    subject = st.selectbox("Select Subject", SUBJECTS, key="ask_subject")
    question = st.text_area(
        "Your Question",
        placeholder="Example: What is Virtual Reality?",
        height=100,
        key="ask_question",
    )
    if st.button("Ask Professor Ayesha", type="primary", key="ask_btn"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Professor Ayesha soch rahi hain..."):
                st.session_state["ask_result"] = answer_question(subject, question)
    if st.session_state.get("ask_result"):
        st.markdown("##### AI Answer")
        st.markdown(st.session_state["ask_result"])

with tab_mcq:
    st.markdown("#### Practice Multiple Choice Questions")
    mcq_subject = st.selectbox("Select Subject", SUBJECTS, key="mcq_subject")
    mcq_topic = st.text_input(
        "Enter Topic",
        placeholder="Example: Introduction to Virtual Reality",
        key="mcq_topic",
    )
    if st.button("Generate MCQs", type="primary", key="mcq_btn"):
        if not mcq_topic.strip():
            st.warning("Please enter a topic.")
        else:
            with st.spinner("MCQs ban rahe hain..."):
                st.session_state["mcq_result"] = make_mcqs(mcq_subject, mcq_topic)
    if st.session_state.get("mcq_result"):
        st.markdown("##### Generated MCQs")
        st.markdown(st.session_state["mcq_result"])

with tab_summary:
    st.markdown("#### Understand Your Chapters Easily")
    sum_subject = st.selectbox("Select Subject", SUBJECTS, key="sum_subject")
    sum_topic = st.text_input(
        "Enter Chapter or Topic",
        placeholder="Example: Introduction to Virtual Reality",
        key="sum_topic",
    )
    if st.button("Generate Summary", type="primary", key="sum_btn"):
        if not sum_topic.strip():
            st.warning("Please enter a chapter or topic.")
        else:
            with st.spinner("Summary ban rahi hai..."):
                st.session_state["sum_result"] = make_summary(sum_subject, sum_topic)
    if st.session_state.get("sum_result"):
        st.markdown("##### Chapter Summary")
        st.markdown(st.session_state["sum_result"])

st.markdown(
    "<center>Professor Ayesha's AI Teaching Assistant | Educational Project</center>",
    unsafe_allow_html=True,
)
