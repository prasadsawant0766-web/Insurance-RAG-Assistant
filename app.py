import os
import re
import streamlit as st
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq

st.set_page_config(page_title="InsureAI | Policy Assistant", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.main {background: #f6f8fc;}
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#176b87); color: white; margin-bottom: 1.2rem;}
.hero h1 {color:white; margin:0;}
.hero p {color:#d8edf4; margin:.4rem 0 0 0;}
div[data-testid="stMetric"] {background:white; padding:14px; border-radius:12px; border:1px solid #e5eaf0;}
</style>
<div class="hero">
<h1>🛡️ InsureAI</h1>
<p>Your Insurance Policy Question & Answer Assistant — answers grounded in your uploaded document.</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((page_no, text))
    return pages

def split_into_chunks(pages, chunk_size=850, overlap=150):
    chunks = []
    for page_no, text in pages:
        clean = re.sub(r"\s+", " ", text).strip()
        start = 0
        while start < len(clean):
            end = min(start + chunk_size, len(clean))
            piece = clean[start:end].strip()
            if piece:
                chunks.append({"text": piece, "page": page_no})
            if end == len(clean):
                break
            start = max(0, end - overlap)
    return chunks

def build_index(chunks, model):
    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

def retrieve(question, chunks, index, model, k=4):
    q_vec = model.encode([question], convert_to_numpy=True, normalize_embeddings=True)
    q_vec = np.asarray(q_vec, dtype="float32")
    scores, ids = index.search(q_vec, min(k, len(chunks)))
    found = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            item = dict(chunks[int(idx)])
            item["score"] = float(score)
            found.append(item)
    return found

def generate_answer(question, context, api_key):
    client = Groq(api_key=api_key)
    prompt = f"""You are InsureAI, an assistant that answers questions ONLY from the insurance policy excerpts below.
Rules:
- Use simple, clear language.
- Do not make up policy terms, amounts, waiting periods, or benefits.
- If the excerpts do not contain the answer, say exactly: "I could not find this information in the uploaded policy document."
- If the policy is unclear or conditional, explain that and advise the user to verify with the insurer.
- This is document assistance, not professional insurance or legal advice.

POLICY EXCERPTS:
{context}

USER QUESTION: {question}

Give a concise answer. Mention relevant section/page if visible in the excerpts."""
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": "Answer strictly from supplied insurance policy context. Never invent facts."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1,
        max_completion_tokens=700
    )
    return response.choices[0].message.content

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Groq API Key", type="password", help="Your key is used only for this session. Never upload it to GitHub.")
    st.caption("Get an API key from console.groq.com")
    st.divider()
    st.markdown("**How it works**")
    st.write("1. Upload a policy PDF")
    st.write("2. Extract and split its text")
    st.write("3. Create embeddings")
    st.write("4. Store vectors in FAISS")
    st.write("5. Retrieve relevant chunks")
    st.write("6. Generate an answer with an LLM")

uploaded = st.file_uploader("📄 Upload an insurance policy PDF", type=["pdf"])
if uploaded:
    with st.spinner("Reading PDF and building the searchable knowledge base... (first run downloads the embedding model)"):
        try:
            pages = extract_pdf_text(uploaded)
            chunks = split_into_chunks(pages)
            if not chunks:
                st.error("No readable text was found. This may be a scanned PDF; please use a text-based PDF.")
                st.stop()
            model = load_embedding_model()
            index = build_index(chunks, model)
            st.session_state["chunks"] = chunks
            st.session_state["index"] = index
            st.session_state["model"] = model
            st.session_state["doc_name"] = uploaded.name
            st.session_state["page_count"] = len(pages)
        except Exception as e:
            st.error(f"Could not process this PDF: {e}")
            st.stop()

if "chunks" in st.session_state:
    c1, c2, c3 = st.columns(3)
    c1.metric("Document", st.session_state["doc_name"][:22])
    c2.metric("Pages with text", st.session_state["page_count"])
    c3.metric("Text chunks", len(st.session_state["chunks"]))
    st.success("Your policy is ready. Ask a question below.")

    if "suggested_question" in st.session_state:
        st.session_state["question_input"] = st.session_state.pop("suggested_question")
    question = st.text_input("💬 Ask a question about your policy", key="question_input", placeholder="Example: What is the waiting period for pre-existing diseases?")
    if st.button("🔍 Ask InsureAI", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Please enter a question.")
        elif not api_key:
            st.warning("Enter your Groq API key in the sidebar to generate an answer.")
        else:
            with st.spinner("Finding relevant policy information and generating your answer..."):
                try:
                    results = retrieve(question, st.session_state["chunks"], st.session_state["index"], st.session_state["model"])
                    context = "\n\n".join([f"[Page {r['page']} | Similarity {r['score']:.2f}]\n{r['text']}" for r in results])
                    answer = generate_answer(question, context, api_key)
                    st.markdown("### 💡 Answer")
                    st.markdown(answer)
                    st.markdown("### 📚 Retrieved policy information")
                    for i, r in enumerate(results, start=1):
                        with st.expander(f"Source {i} — Page {r['page']} — similarity {r['score']:.2f}"):
                            st.write(r["text"])
                except Exception as e:
                    st.error(f"Something went wrong: {e}")

    st.markdown("### ✨ Try these example questions")
    examples = [
        "What benefits are covered under this policy?",
        "What is the waiting period for pre-existing diseases?",
        "What documents are needed to make a claim?",
        "Are maternity expenses covered?",
        "Does the policy cover cosmetic surgery?"
    ]
    cols = st.columns(2)
    for i, q in enumerate(examples):
        with cols[i % 2]:
            if st.button(q, key=f"example_{i}", use_container_width=True):
                st.session_state["suggested_question"] = q
                st.rerun()
else:
    st.info("Upload a policy PDF to begin. A sample fictional policy is included in the project's sample_data folder.")
    st.markdown("**Important:** This tool explains the uploaded document. It does not decide whether a real insurance claim will be approved.")
