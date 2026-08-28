
import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate


# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(page_title="PDF Q&A (RAG)", page_icon="📄", layout="wide")
st.title("📄 PDF Question-Answer System")
st.caption("LangChain + Ollama + ChromaDB + Streamlit")


# ------------------------------------------------------------------
# Session state init
# ------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []          # list of (question, answer) tuples for the chain
if "messages" not in st.session_state:
    st.session_state.messages = []              # list of {"role": ..., "content": ...} for display
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
if "llm" not in st.session_state:
    st.session_state.llm = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


# ------------------------------------------------------------------
# Custom prompt: forces the model to admit when the answer
# is not present in the retrieved context (requirement 9)
# ------------------------------------------------------------------
QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant answering questions using ONLY the context below,
which was extracted from user-uploaded PDF documents.

Rules:
- Answer strictly using the given context.
- If the answer cannot be found in the context, respond exactly with:
  "I couldn't find an answer to that in the uploaded documents."
- Do not use outside knowledge or make anything up.

Context:
{context}

Question: {question}

Answer:""",
)

# Used to rewrite a follow-up question into a standalone one, given prior turns
# (requirement 8: chat history awareness without relying on ConversationalRetrievalChain,
# which has a known incompatibility with the legacy Ollama LLM class)
CONDENSE_PROMPT = PromptTemplate(
    input_variables=["chat_history", "question"],
    template="""Given the conversation history and a follow-up question, rewrite the
follow-up question as a standalone question that includes any necessary context.
If the follow-up question is already standalone, or there is no history, return it unchanged.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question:""",
)


# ------------------------------------------------------------------
# Step 1-5: Load PDFs -> split -> embed -> store in Chroma
# ------------------------------------------------------------------
def build_vector_db(uploaded_files):
    all_documents = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for uploaded_file in uploaded_files:
            # Save the uploaded PDF to a temp path so PyPDFLoader can read it
            tmp_path = os.path.join(tmp_dir, uploaded_file.name)
            with open(tmp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # 2. Extract text
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()

            # tag each chunk's source with the original filename for traceability
            for doc in docs:
                doc.metadata["source"] = uploaded_file.name

            all_documents.extend(docs)

    # 3. Split the documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(all_documents)

    # 4. Generate embeddings
    embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")

    # 5. Store embeddings in ChromaDB (fresh in-memory collection per session/upload)
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    return vector_db


# ------------------------------------------------------------------
# Step 6-7: Retriever + Ollama LLM
# Step 8: manual chat-history handling (condense -> retrieve -> answer)
#
# NOTE: We do this manually instead of using ConversationalRetrievalChain.
# That chain's internal question-generator step expects chat-model-style
# output objects (with a `.content` attribute), which breaks with the
# legacy `langchain_community.llms.Ollama` class (returns a plain string) -
# hence the "'str' object has no attribute 'content'" error. Calling the
# LLM directly with .invoke() and handling strings ourselves avoids that.
# ------------------------------------------------------------------
def get_llm():
    return Ollama(model="gemma3:latest")


def format_chat_history(chat_history):
    if not chat_history:
        return "(no previous conversation)"
    lines = []
    for q, a in chat_history:
        lines.append(f"User: {q}")
        lines.append(f"Assistant: {a}")
    return "\n".join(lines)


def condense_question(llm, question, chat_history):
    if not chat_history:
        return question
    prompt = CONDENSE_PROMPT.format(
        chat_history=format_chat_history(chat_history),
        question=question,
    )
    standalone = llm.invoke(prompt)
    return standalone.strip()


def answer_question(llm, vector_db, question, chat_history):
    # rewrite follow-ups into standalone questions so retrieval works well
    standalone_question = condense_question(llm, question, chat_history)

    # 6. Retrieve relevant chunks
    retriever = vector_db.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(standalone_question)

    context = "\n\n".join(doc.page_content for doc in docs)

    # 7. Generate the answer with Ollama, using the strict "answer only from
    #    context" prompt (requirement 9)
    prompt = QA_PROMPT.format(context=context, question=standalone_question)
    answer = llm.invoke(prompt).strip()

    return answer, docs


# ------------------------------------------------------------------
# Sidebar: upload + process (requirement 1)
# ------------------------------------------------------------------
with st.sidebar:
    st.header("Upload PDFs")
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Process Documents", type="primary", disabled=not uploaded_files):
        with st.spinner("Extracting text, chunking, and building the vector store..."):
            st.session_state.vector_db = build_vector_db(uploaded_files)
            st.session_state.llm = get_llm()
            st.session_state.processed_files = [f.name for f in uploaded_files]
            st.session_state.chat_history = []
            st.session_state.messages = []
        st.success(f"Processed {len(uploaded_files)} PDF(s). Ready to chat!")

    if st.session_state.processed_files:
        st.markdown("**Indexed files:**")
        for name in st.session_state.processed_files:
            st.markdown(f"- {name}")

    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.session_state.messages = []
        st.rerun()


# ------------------------------------------------------------------
# Main chat interface (requirement 10)
# ------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your uploaded PDFs...")

if question:
    if st.session_state.vector_db is None:
        st.warning("Please upload and process at least one PDF first.")
    else:
        # show the user's message immediately
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # 6-9. Retrieve + answer, with chat history considered manually
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = answer_question(
                    st.session_state.llm,
                    st.session_state.vector_db,
                    question,
                    st.session_state.chat_history,
                )

                st.markdown(answer)

                # show which PDFs/pages the answer came from, if any
                if sources and "couldn't find" not in answer.lower():
                    with st.expander("Sources"):
                        seen = set()
                        for doc in sources:
                            label = f"{doc.metadata.get('source', 'unknown')} (page {doc.metadata.get('page_label', '?')})"
                            if label not in seen:
                                st.markdown(f"- {label}")
                                seen.add(label)

        # 8. Update running chat history and display history
        st.session_state.chat_history.append((question, answer))
        st.session_state.messages.append({"role": "assistant", "content": answer})
