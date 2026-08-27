<div align="center">

# 🤖 RAG Based Chatbot

### Retrieval-Augmented Generation using Mistral AI • LangChain • ChromaDB

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-Framework-success?style=for-the-badge)
![Mistral](https://img.shields.io/badge/Mistral-AI-orange?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-red?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</div>

---

# 📖 Overview

This project is a **Retrieval-Augmented Generation (RAG)** chatbot that answers questions from a PDF document.

Instead of relying only on an LLM's pretrained knowledge, the chatbot first retrieves the most relevant chunks of text from a vector database and then generates an accurate, context-aware answer using **Mistral AI**.

The application is built using **LangChain**, **Mistral AI**, and **ChromaDB**, following a simple pipeline: load → split → embed → store → retrieve → generate.

---

# ✨ Features

- 📄 Document-based Question Answering
- ⚡ Mistral AI Integration (Embeddings + Chat model)
- 🧠 Semantic Search using Embeddings
- 🗂 ChromaDB Vector Database (persisted locally)
- 🔎 Context-aware Retrieval
- 📚 PDF Document Loading
- 🔒 Environment Variable Support
- 💬 Simple CLI Chat Interface

---

# 🛠️ Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python |
| Framework | LangChain |
| LLM | Mistral AI |
| Vector Store | ChromaDB |
| Embeddings | Mistral AI Embeddings |
| Environment | Python Dotenv |
| Version Control | Git & GitHub |

---

# 📂 Project Structure

```text
RAG-Based-Chatbot/
│
├── chroma-db/
│
├── document loaders/
│   └── 1.LLM Report.pdf
│
├── main.py
├── requirements.txt
├── README.md
└── .env
```

---

# 🧠 RAG Workflow

```text
               User Question
                     │
                     ▼
             Generate Embedding
                     │
                     ▼
         Search Similar Documents
             (ChromaDB Vector Store)
                     │
                     ▼
         Retrieve Relevant Chunks
                     │
                     ▼
          Build Prompt with Context
                     │
                     ▼
              Mistral AI Model
                     │
                     ▼
              Final AI Response
```

---

# 🔄 System Architecture

```mermaid
flowchart TD

A[User Query]
B[Embedding Model - Mistral]
C[Vector Store - ChromaDB]
D[Retriever]
E[Prompt Template]
F[Mistral Chat Model]
G[Generated Response]

A --> B
B --> C
C --> D
D --> E
E --> F
F --> G
```

---

# 🚀 Installation

Clone Repository

```bash
git clone https://github.com/ishalolage/RAG-Based-Chatbot.git
```

Go inside project

```bash
cd RAG-Based-Chatbot
```

Create Virtual Environment

```bash
python -m venv venv
```

Activate Environment

### Mac/Linux

```bash
source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a **.env** file inside the root directory.

```env
MISTRAL_API_KEY=your_mistral_key
```

---

# ▶️ Running the Project

```bash
python main.py
```

This will:
1. Load and chunk the PDF
2. Create embeddings and store them in ChromaDB
3. Start a CLI chat loop where you can ask questions about the document

Type `0` at any time to exit the chat.

---

# 📊 Modules

✔ Document Loader (PyPDFLoader)

✔ Text Splitter (RecursiveCharacterTextSplitter)

✔ Embedding Generator (MistralAIEmbeddings)

✔ Vector Store (Chroma)

✔ Retriever (similarity search)

✔ Prompt Engineering (ChatPromptTemplate)

✔ Mistral AI Chat Model

✔ Response Generation

---

# 🎯 Future Improvements

- Support Multiple PDFs
- Skip re-embedding if vector store already exists
- Structured Output (Pydantic schema for answers)
- Chat History / Memory Support
- Streaming Responses
- FastAPI Backend
- Docker Support
- Cloud Deployment

---

# 👨‍💻 Author

<div align="center">

**GitHub:** [ishalolage](https://github.com/ishalolage)

**Repo:** [RAG-Based-Chatbot](https://github.com/ishalolage/RAG-Based-Chatbot)

</div>

---

<div align="center">

## ⭐ If you found this project useful, consider giving it a Star ⭐

</div>