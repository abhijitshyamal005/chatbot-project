# Code Companion: An LLM-Powered Chatbot for Developers

This repository contains the source code for "Code Companion," an LLM-powered chatbot built for a university assessment. The project demonstrates how to build a smart, Retrieval-Augmented Generation (RAG) based system using Python and modern AI services.

**Project Video:** [Link to your 5-10 minute project explanation video]

---

## 1. Problem Statement

### The Problem
Software developers, especially those early in their careers or learning new technologies, frequently encounter challenges when searching for accurate, relevant, and high-quality information. Standard search engines often return a flood of results, including outdated forum posts, irrelevant blog articles, or overly complex documentation. Sifting through this noise is time-consuming and can disrupt a developer's workflow and learning process. There is a need for a focused tool that provides quick, reliable answers based on a curated set of high-quality knowledge.

### The Solution: Code Companion
**Code Companion** is a specialized chatbot designed to address this problem. It acts as an intelligent assistant for programmers, providing clear and concise answers to their questions. Unlike a general-purpose chatbot, Code Companion answers questions exclusively using a trusted, pre-defined knowledge base of technical articles and documentation. This ensures that the information provided is accurate, relevant, and free from the noise of the open web.

### Target Users
- **Students and Aspiring Developers:** Individuals who are learning programming fundamentals and need a reliable tool for quick explanations.
- **Junior Developers:** Professionals in the early stages of their careers who need to quickly look up concepts and syntax.
- **Experienced Developers:** Senior programmers who are exploring a new language, framework, or technology and require a fast way to get up to speed on core concepts.

---

## 2. Architecture and RAG Flow

This project is built using a **Retrieval-Augmented Generation (RAG)** architecture. RAG enhances the capabilities of a Large Language Model (LLM) by grounding it with information from a private, external knowledge base. This approach minimizes model "hallucinations" and ensures that the chatbot's responses are based on factual, verifiable data.

The flow of information is as follows:

1.  **Data Loading:** The knowledge base, stored as a simple `articles.csv` file, is loaded and processed. Each row in the CSV represents a technical article or document.
2.  **Document Splitting (Chunking):** The loaded documents are split into smaller, more manageable chunks. This allows the system to find the most relevant pieces of text for a given user query.
3.  **Embedding and Indexing:**
    -   Each text chunk is converted into a numerical vector representation (an "embedding") using an **Embedding Model** (like Azure's `text-embedding-ada-002`).
    -   These embeddings are stored in a **Vector Store** (in this case, FAISS), which creates a searchable index of the entire knowledge base.
4.  **User Query and Retrieval:**
    -   When a user asks a question (e.g., "What is the Python GIL?"), their query is also converted into an embedding using the same model.
    -   The system performs a similarity search on the vector store to find the text chunks with embeddings that are most similar to the query embedding. These chunks become the "context" for the LLM.
5.  **Augmented Generation (LLM Prompting):**
    -   The retrieved context and the original user query are inserted into a carefully crafted prompt template.
    -   This combined prompt is sent to a powerful **Large Language Model** (like Azure's `gpt-35-turbo`). The LLM is instructed to answer the user's question based *only* on the provided context.
6.  **Response to User:** The final, context-grounded answer from the LLM is returned to the user.

![RAG Architecture Diagram](https://i.imgur.com/4g5v7zJ.png)
*A generic diagram illustrating the RAG flow.*

---

## 3. AI and Cloud Services Used

This project is designed to be run with **Azure AI Foundry**, but the use of the LangChain framework makes it adaptable to other cloud providers like AWS Bedrock.

### Core Components
-   **Large Language Model (LLM):** The core reasoning engine of the chatbot.
    -   **Service:** Azure OpenAI Service
    -   **Model:** Configured to use a deployment of a model like `gpt-3.5-turbo` or `gpt-4`.
-   **Embedding Model:** Responsible for converting text into vector representations.
    -   **Service:** Azure OpenAI Service
    -   **Model:** Configured to use a deployment of `text-embedding-ada-002`.
-   **Vector Store / Retrieval:** The mechanism for storing and searching the knowledge base.
    -   **Mechanism:** In this project, we use **FAISS** (Facebook AI Similarity Search), which is a local, in-memory vector store. This simplifies setup and avoids the need for an additional cloud database service, making it ideal for rapid prototyping. For a production-scale application, this could be replaced with **Azure AI Search** (formerly Cognitive Search).
-   **Orchestration Framework:** **LangChain** is used to connect all the components together, manage the flow of data, and simplify the implementation of the RAG pipeline.

### ⭐ Bonus: External Data Integration
This chatbot fulfills the bonus requirement by connecting to an external data source: a **CSV file** (`data/articles.csv`). This file acts as the curated knowledge base for the chatbot. The implementation demonstrates how a RAG system can be grounded in any structured data source, which could easily be extended to a PostgreSQL database, a public API, or a Google Sheet.

---

## 4. Setup and Run Instructions

Follow these steps to set up and run the project locally.

### Prerequisites
-   Python 3.8 or higher
-   An Azure account with access to the Azure OpenAI Service. You will need to have deployed both a **Chat** model (e.g., `gpt-35-turbo`) and an **Embedding** model (e.g., `text-embedding-ada-002`).

### Step 1: Clone the Repository
```bash
git clone <your-repo-url>
cd <your-repo-directory>
```

### Step 2: Set Up a Virtual Environment
It is highly recommended to use a virtual environment to manage dependencies.

```bash
# For Windows
python -m venv venv
venv\Scripts\activate

# For macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
Install all the required Python packages from the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables
You will need to provide your Azure credentials to the application.

1.  Rename the `.env.example` file to `.env`:
    ```bash
    # For Windows
    rename .env.example .env

    # For macOS/Linux
    mv .env.example .env
    ```
2.  Open the `.env` file and fill in your specific Azure OpenAI details:
    ```
    AZURE_OPENAI_API_KEY="YOUR_AZURE_OPENAI_API_KEY"
    AZURE_OPENAI_ENDPOINT="YOUR_AZURE_OPENAI_ENDPOINT"
    AZURE_OPENAI_LLM_DEPLOYMENT_NAME="YOUR_LLM_DEPLOYMENT_NAME"
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME="YOUR_EMBEDDING_DEPLOYMENT_NAME"
    AZURE_OPENAI_API_VERSION="2023-05-15" # Or your specific API version
    ```

### Step 5: Run the Chatbot
You can now run the chatbot from your terminal using the interactive command-line interface.

```bash
python -m src.main
```

The application will initialize the models and vector store. Once you see the `Initialization complete` message, you can start asking questions.

**Example Interaction:**
```
Welcome to Code Companion!
...
Initialization complete. You can now ask your questions.
--------------------------------------------------
You: What is a Python decorator?
Bot: A decorator in Python is a design pattern that allows you to add new functionality to an existing object without modifying its structure. They are often used for tasks like logging, timing functions, or enforcing authentication. For example, a decorator could automatically log the arguments and return value of a function every time it is called.
Source: https://example.com/python-decorators
```

---

## 5. Key Learnings and Challenges

*(This section is a placeholder for you to fill out based on your personal experience building and running this project. Here are some ideas of what to discuss in your video and documentation.)*

### Key Learnings
-   **Power of RAG:** Understanding how RAG architecture significantly improves the reliability of LLM responses by grounding them in factual data.
-   **Importance of Data Quality:** Realizing that the performance of a RAG system is highly dependent on the quality and structure of the source documents.
-   **Role of Embedding Models:** Gaining insight into how embedding models translate text into a meaningful numerical format that enables semantic search.
-   **Orchestration with LangChain:** Appreciating how frameworks like LangChain accelerate development by providing high-level abstractions for complex AI workflows.

### Challenges
-   **Credential Management:** Ensuring that API keys and endpoints were configured correctly was a critical first step that required careful attention.
-   **Prompt Engineering:** Crafting the perfect prompt template took a few iterations. It was a balance between giving the LLM clear instructions and not being overly restrictive.
-   **Choosing the Right Chunk Size:** Experimenting with `chunk_size` and `chunk_overlap` to find the optimal balance. If chunks are too large, the context might be too noisy; if they are too small, the context might be incomplete.
