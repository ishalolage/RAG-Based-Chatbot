"""
Streamlit UI for a PDF RAG chatbot.

Pipeline: load PDF -> split into chunks -> create embeddings -> store in Chroma
-> retrieve relevant chunks -> answer with Mistral LLM using only that context.

Run with:
    streamlit run rag_streamlit_app.py

Requires a .env file (or environment variables) with your Mistral API key,
e.g. MISTRAL_API_KEY=xxxxxxxx
"""

import os
import shutil
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------
PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.
            Use only the provided context to answer the question.

            If the answer is not present in the context,
            say: "I could not find the answer in the document."
            """,
        ),
        (
            "human",
            """Context:
            {context}

            Question:
            {question}
            """,
        ),
    ]
)


# ---------------------------------------------------------------------------
# Core RAG helpers
# ---------------------------------------------------------------------------
def build_vectorstore(pdf_path: str, persist_dir: str, chunk_size: int, chunk_overlap: int):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)

    embedding_model = MistralAIEmbeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_dir,
    )
    return vectorstore, len(chunks)


def get_llm(model_name: str):
    return ChatMistralAI(model=model_name)


def answer_question(retriever, llm, question: str):
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    final_prompt = PROMPT.invoke({"context": context, "question": question})
    response = llm.invoke(final_prompt)
    return response.content, docs


# ---------------------------------------------------------------------------
# Session state setup
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": ..., "content": ...}
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "persist_dir" not in st.session_state:
    st.session_state.persist_dir = None
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# ---------------------------------------------------------------------------
# Sidebar: upload + settings + build index
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📄 Document Setup")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    with st.expander("Advanced settings"):
        chunk_size = st.number_input("Chunk size", min_value=200, max_value=4000, value=1000, step=100)
        chunk_overlap = st.number_input("Chunk overlap", min_value=0, max_value=1000, value=10, step=10)
        top_k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=10, value=4)
        model_name = st.text_input("Mistral chat model", value="mistral-small-2506")

    build_clicked = st.button("Build / Rebuild Index", type="primary", disabled=uploaded_file is None)

    if build_clicked and uploaded_file is not None:
        with st.spinner("Reading PDF, creating embeddings, and building Chroma index..."):
            # clean up any previous persist dir
            if st.session_state.persist_dir and os.path.exists(st.session_state.persist_dir):
                shutil.rmtree(st.session_state.persist_dir, ignore_errors=True)

            tmp_dir = tempfile.mkdtemp()
            pdf_path = os.path.join(tmp_dir, uploaded_file.name)
            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            persist_dir = tempfile.mkdtemp()

            try:
                vectorstore, n_chunks = build_vectorstore(
                    pdf_path, persist_dir, chunk_size, chunk_overlap
                )
                retriever = vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": top_k},
                )

                st.session_state.vectorstore = vectorstore
                st.session_state.retriever = retriever
                st.session_state.persist_dir = persist_dir
                st.session_state.processed_file = uploaded_file.name
                st.session_state.messages = []  # reset chat on new document

                st.success(f"Index built: {n_chunks} chunks from '{uploaded_file.name}'.")
            except Exception as e:
                st.error(f"Failed to build index: {e}")

    if st.session_state.processed_file:
        st.info(f"Active document: **{st.session_state.processed_file}**")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main: chat interface
# ---------------------------------------------------------------------------
st.title("📄 PDF RAG Chatbot")
st.caption("Upload a PDF, build the index, then ask questions grounded only in that document.")

if st.session_state.retriever is None:
    st.warning("Upload a PDF and click **Build / Rebuild Index** in the sidebar to get started.")
else:
    # replay history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask a question about the document...")

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    llm = get_llm(model_name)
                    answer, source_docs = answer_question(
                        st.session_state.retriever, llm, user_query
                    )
                except Exception as e:
                    answer = f"Error while generating answer: {e}"
                    source_docs = []

                st.markdown(answer)

                if source_docs:
                    with st.expander("Sources used"):
                        for i, d in enumerate(source_docs, start=1):
                            page = d.metadata.get("page", "N/A")
                            st.markdown(f"**Chunk {i} (page {page})**")
                            st.text(d.page_content[:500])

        st.session_state.messages.append({"role": "assistant", "content": answer})