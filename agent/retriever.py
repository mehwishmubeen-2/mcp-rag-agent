
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

def load_pdfs(pdf_folder="data/pdfs"):
    all_docs = []
    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            path = os.path.join(pdf_folder, filename)
            loader = PyPDFLoader(path)
            docs = loader.load()
            all_docs.extend(docs)
            print(f"Loaded: {filename} — {len(docs)} pages")
    return all_docs

# ✅ IMPROVEMENT 1 — auto chunk size based on document length
def smart_chunk_size(docs):
    total_pages = len(docs)

    if total_pages <= 3:
        # Short doc (CV, 1-pager) — small chunks to keep details separate
        return {"chunk_size": 200, "chunk_overlap": 30}
    elif total_pages <= 20:
        # Medium doc (report, article) — medium chunks
        return {"chunk_size": 500, "chunk_overlap": 100}
    else:
        # Long doc (textbook, manual) — large chunks for more context
        return {"chunk_size": 1000, "chunk_overlap": 150}

def split_documents(docs):
    settings = smart_chunk_size(docs)
    print(f"Auto chunk size: {settings['chunk_size']} "
          f"(based on {len(docs)} pages)")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"]
    )
    chunks = splitter.split_documents(docs)
    print(f"Total chunks created: {len(chunks)}")
    return chunks

def create_vector_db(chunks, persist_dir="vector_db"):
    embedding_fn = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_fn,
        persist_directory=persist_dir
    )
    print("Vector database saved!")
    return db

def load_db(persist_dir="vector_db"):
    embedding_fn = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_fn
    )

def ask_question(question, db):

    # ✅ IMPROVEMENT 2 — MMR retrieval (prevents duplicate chunks automatically)
    # MMR = Maximum Marginal Relevance
    # Instead of just "find most similar chunks", it finds:
    # "most similar BUT also most DIFFERENT from each other"
    # This is why you were getting 4 identical chunks — cosine similarity
    # doesn't care about duplicates. MMR does.
    retriever = db.as_retriever(
        search_type="mmr",               # ← the key change
        search_kwargs={
            "k": 6,                      # return 6 chunks
            "fetch_k": 20,               # scan 20 candidates first
            "lambda_mult": 0.7           # 0=max diversity, 1=max similarity
        }
    )

    docs = retriever.invoke(question)

    # ✅ IMPROVEMENT 3 — deduplicate retrieved chunks just in case
    seen = set()
    unique_docs = []
    for doc in docs:
        content = doc.page_content.strip()
        if content not in seen:
            seen.add(content)
            unique_docs.append(doc)

    context = "\n\n".join([doc.page_content for doc in unique_docs])

    prompt = f"""You are a helpful assistant reading a document.
Extract and list specific details from the context to answer the question.
If names, project titles, skills, or any specific items are mentioned, 
list them exactly as written. Be detailed and specific.

Context:
{context}

Question: {question}
Answer:"""

    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    response = llm.invoke(prompt)
    return response.content