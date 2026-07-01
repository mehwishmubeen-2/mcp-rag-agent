# agent/reflection.py

from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

REFLECTION_PROMPT = """You are evaluating an AI agent's answer.

Question: {question}
Answer: {answer}

Give a confidence score 0-100.
- 90-100 : perfect, complete answer
- 70-89  : good, mostly complete
- 50-69  : partial, missing details
- 0-49   : poor, wrong or empty

Respond in EXACTLY this format on one line:
SCORE:85 STATUS:DONE

Use STATUS:DONE if score >= 70, STATUS:SEARCH_MORE if score < 70.
"""

def reflect(question: str, answer: str) -> dict:
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

    # ✅ Truncate answer to 1000 chars — prevents token overflow on free tier
    truncated_answer = answer[:1000] if answer and len(answer) > 1000 else answer

    result = llm.invoke(
        REFLECTION_PROMPT.format(
            question=question,
            answer=truncated_answer
        )
    ).content.strip()

    print(f"  [Reflection raw output: {result}]")

    score  = 75
    status = "DONE"

    for part in result.split():
        if part.startswith("SCORE:"):
            try:
                score = int(part.replace("SCORE:", ""))
            except ValueError:
                score = 75
        if part.startswith("STATUS:"):
            status = part.replace("STATUS:", "").strip()

    print(f"  [Reflection: score={score}, status={status}]")
    return {"score": score, "status": status}