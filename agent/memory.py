# agent/memory.py

from langchain_groq import ChatGroq
from langchain_classic.memory import ConversationBufferMemory        # ✅ langchain_classic
from langchain_classic.chains import ConversationalRetrievalChain    # ✅ langchain_classic
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

session_memories = {}

def get_memory(session_id: str) -> ConversationBufferMemory:
    if session_id not in session_memories:
        chat_history = ChatMessageHistory()
        session_memories[session_id] = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
            chat_memory=chat_history
        )
    return session_memories[session_id]

def clear_memory(session_id: str):
    if session_id in session_memories:
        del session_memories[session_id]

def build_prompt() -> PromptTemplate:
    template = """You are a helpful assistant reading a document.
Extract and list specific details from the context to answer the question.
If names, project titles, skills, or any specific items are mentioned,
list them exactly as written. Be detailed and specific.
If you truly cannot find the answer in the context, say "I don't know".

Context:
{context}

Chat History:
{chat_history}

Question: {question}
Answer:"""
    return PromptTemplate(
        input_variables=["context", "chat_history", "question"],
        template=template
    )

def create_chain_with_memory(db, session_id: str):
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    memory = get_memory(session_id)

    retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 6,
            "fetch_k": 20,
            "lambda_mult": 0.7
        }
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": build_prompt()}
    )
    return chain