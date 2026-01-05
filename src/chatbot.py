import os
from dotenv import load_dotenv
from typing import Optional, List

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain.vectorstores.faiss import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from langchain.docstore.document import Document

from src.data_loader import load_articles_from_csv, split_documents

class CodeCompanionBot:
    """
    An LLM-powered chatbot to answer programming questions using a RAG architecture.
    """

    def __init__(self, data_file_path: str):
        """
        Initializes the chatbot, models, and RAG pipeline.

        Args:
            data_file_path: Path to the CSV file containing the knowledge base.
        """
        load_dotenv()
        self._validate_env_vars()

        self.llm = AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_OPENAI_LLM_DEPLOYMENT_NAME"),
            openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        )
        self.embeddings = AzureOpenAIEmbeddings(
            azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME"),
            openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        )
        
        print("Loading and processing documents...")
        docs = load_articles_from_csv(data_file_path)
        chunks = split_documents(docs)
        
        print("Initializing vector store...")
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        
        self.chain = self._create_rag_chain()
        print("Chatbot is ready.")

    def _validate_env_vars(self):
        """Validates that all required environment variables are set."""
        required_vars = [
            "AZURE_OPENAI_API_KEY",
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_LLM_DEPLOYMENT_NAME",
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME",
        ]
        missing_vars = [var for var in required_vars if not os.getenv(var)]
        if missing_vars:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing_vars)}. "
                "Please check your .env file."
            )

    def _create_rag_chain(self):
        """Creates the RAG chain for processing queries."""
        template = """
        You are 'Code Companion', a helpful AI assistant for programmers.
        Your goal is to answer questions clearly and concisely based on the provided context.
        If the context doesn't contain the answer, state that you don't have enough information.
        Always provide the source URL from the metadata if you use the context to answer.
        
        Context:
        {context}
        
        Question:
        {question}
        
        Answer:
        """
        prompt = ChatPromptTemplate.from_template(template)

        def format_docs(docs: List[Document]) -> str:
            """Formats the retrieved documents into a single string."""
            return "\n\n".join(
                f"Content: {doc.page_content}\nSource: {doc.metadata.get('source', 'N/A')}"
                for doc in docs
            )

        rag_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return rag_chain

    def ask(self, question: str) -> str:
        """
        Asks the chatbot a question and returns the answer.

        Args:
            question: The user's question.

        Returns:
            The chatbot's answer.
        """
        if not question:
            return "Please ask a question."
        
        try:
            return self.chain.invoke(question)
        except Exception as e:
            # This is a broad exception clause, but useful for debugging API/env issues.
            # In a production scenario, more specific errors should be caught.
            return f"An error occurred: {e}. Please check your Azure credentials and configuration."

if __name__ == '__main__':
    # This is an example of how to use the bot.
    # It will fail if the .env file is not set up correctly.
    print("Initializing bot for a test run...")
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(current_dir, '..')
    data_path = os.path.join(project_root, 'data', 'articles.csv')

    try:
        bot = CodeCompanionBot(data_file_path=data_path)
        test_question = "What is the Python GIL and how does it affect multi-threaded programs?"
        print(f"\n--- Asking Test Question ---\n{test_question}\n")
        answer = bot.ask(test_question)
        print(f"\n--- Answer ---\n{answer}\n")

    except ValueError as e:
        print(f"Configuration Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during initialization: {e}")
        print("Please ensure your .env file is correctly configured with your Azure credentials.")
