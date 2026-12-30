
import os
import requests
import chromadb

from pypdf import PdfReader
from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

os.makedirs("uploads", exist_ok=True)

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_or_create_collection(
    name="pdf_documents"
)

embedding_model = TextEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


def process_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    chunks = []
    metadata = []

    for page_no, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():

            page_chunks = splitter.split_text(text)

            for chunk in page_chunks:
                chunks.append(chunk)
                metadata.append({"page": page_no})

    if not chunks:
        raise ValueError("No readable text found in PDF.")

    embeddings = list(embedding_model.embed(chunks))

    file_id = os.path.basename(pdf_path)

    collection.delete(
        where={"source": file_id}
    )

    ids = [
        f"{file_id}_{i}"
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=[e.tolist() for e in embeddings],
        metadatas=[
            {"source": file_id, "page": m["page"]}
            for m in metadata
        ]
    )

    return len(chunks)


def ask_question(question, file_name):

    query_embedding = list(
        embedding_model.embed([question])
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=3,
        where={"source": file_name}
    )

    documents = results["documents"][0]
    sources = results["metadatas"][0]

    context = "\n\n".join(documents)

    prompt = f"""
    Answer the question using only the given PDF context.

    Context:
    {context}

    Question:
    {question}

    If the answer is not present in the context,
    say that the information is not available in the PDF.
    """

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    answer = response.json()["response"]

    pages = sorted(set(s["page"] for s in sources))

    return answer, pages
