# 📄 PDF Question-Answer System

A local **Retrieval-Augmented Generation (RAG)** application that allows users to upload multiple PDF documents and ask questions about their content through a conversational Streamlit interface.

The application uses **LangChain, Ollama, ChromaDB, and Streamlit** to build the complete PDF-to-answer pipeline locally.

## 🚀 Features

* Upload multiple PDF documents
* Extract text from PDFs
* Split documents into smaller chunks
* Generate embeddings using Ollama
* Store embeddings in ChromaDB
* Retrieve relevant document chunks
* Generate answers using a local Ollama LLM
* Maintain conversational chat history
* Handle follow-up questions
* Refuse to answer when the required information is not available in the uploaded documents
* Display source PDF and page information
* Interactive Streamlit chat interface
* Fully local LLM and embedding workflow

## 🏗️ Architecture

```text
                    PDF Documents
                          │
                          ▼
                   PDF Text Extraction
                          │
                          ▼
                   Document Chunking
                          │
                          ▼
                Ollama Embeddings
                (nomic-embed-text)
                          │
                          ▼
                     ChromaDB
                  Vector Database
                          │
                          │
User Question ────────────┤
                          ▼
                  Question Condensing
                  using Chat History
                          │
                          ▼
                  Similarity Search
                          │
                          ▼
                 Relevant PDF Chunks
                          │
                          ▼
                    Prompt + Context
                          │
                          ▼
                  Ollama LLM (gemma3)
                          │
                          ▼
                       Answer
                          │
                          ▼
                    Streamlit UI
```

## 🔄 RAG Workflow

The application follows a standard Retrieval-Augmented Generation pipeline:

### 1. Upload PDFs

Users can upload one or more PDF files through the Streamlit sidebar.

### 2. Extract Text

`PyPDFLoader` loads the PDF documents and extracts their text page by page.

### 3. Split Documents

The extracted documents are divided into smaller chunks.

Current configuration:

```python
chunk_size = 500
chunk_overlap = 50
```

Chunking allows the retrieval system to search smaller, more relevant sections of the documents.

### 4. Generate Embeddings

The application uses Ollama's:

```text
nomic-embed-text
```

to convert document chunks into vector embeddings.

### 5. Store Embeddings

The embeddings are stored in **ChromaDB**, which acts as the vector database.

### 6. Retrieve Relevant Chunks

When the user asks a question, the application performs a similarity search and retrieves the top 4 relevant chunks.

```python
retriever = vector_db.as_retriever(
    search_kwargs={"k": 4}
)
```

### 7. Generate the Answer

The retrieved chunks are passed to the Ollama LLM along with a custom prompt.

The prompt instructs the model to use **only the retrieved PDF context**.

### 8. Handle Follow-Up Questions

The application maintains chat history and uses a separate prompt to convert follow-up questions into standalone questions.

For example:

```text
User: What is the company's revenue?

Assistant: The revenue was $10 million.

User: What about the previous year?
```

The second question can be rewritten internally as:

```text
What was the company's revenue in the previous year?
```

This improves retrieval because the vector database receives a self-contained question.

### 9. Handle Questions Outside the PDFs

The system is explicitly instructed not to use outside knowledge.

If the required information cannot be found in the retrieved context, it returns:

```text
I couldn't find an answer to that in the uploaded documents.
```

This helps reduce unsupported answers and hallucinations.


## 💬 Example Usage

1. Upload one or more PDFs.
2. Click **Process Documents**.
3. Ask a question about the uploaded documents.
4. The system retrieves relevant chunks.
5. Ollama generates an answer based on the retrieved context.
6. PDF/page sources can be expanded below the response.
7. Ask follow-up questions while maintaining the conversation context.

A particularly useful learning was understanding that an LLM does not need to receive an entire document. Instead, a retrieval layer can identify the most relevant pieces of information and provide those pieces as context to the model.

## ⭐ If you find this project useful

Feel free to explore the repository, experiment with the RAG pipeline, and build on top of it.
