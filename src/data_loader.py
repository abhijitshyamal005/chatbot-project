import pandas as pd
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from typing import List

def load_articles_from_csv(file_path: str) -> List[Document]:
    """
    Loads programming articles from a CSV file.

    Args:
        file_path: The path to the CSV file.

    Returns:
        A list of Document objects, where each document represents an article.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} was not found.")

    df = pd.read_csv(file_path)
    
    documents = []
    for _, row in df.iterrows():
        # Combine title and content for a richer document context
        content = f"Title: {row['title']}\n\n{row['content']}"
        metadata = {"source": row["url"], "title": row["title"]}
        doc = Document(page_content=content, metadata=metadata)
        documents.append(doc)
        
    return documents

def split_documents(documents: List[Document]) -> List[Document]:
    """
    Splits the documents into smaller chunks for efficient processing.

    Args:
        documents: A list of Document objects.

    Returns:
        A list of smaller Document chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunked_documents = text_splitter.split_documents(documents)
    return chunked_documents

if __name__ == '__main__':
    # Example usage: Load and split articles
    # This assumes the script is run from the root of the project
    # and the data file is in the 'data' directory.
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(current_dir, '..')
    data_file_path = os.path.join(project_root, 'data', 'articles.csv')
    
    print(f"Loading data from: {data_file_path}")
    
    try:
        articles = load_articles_from_csv(data_file_path)
        print(f"Successfully loaded {len(articles)} articles.")
        
        chunks = split_documents(articles)
        print(f"Split articles into {len(chunks)} chunks.")
        
        # Print a sample chunk
        if chunks:
            print("\n--- Sample Chunk ---")
            print(chunks[0].page_content)
            print(f"Metadata: {chunks[0].metadata}")
            print("--------------------
")

    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
