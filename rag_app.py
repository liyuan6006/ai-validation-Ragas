from langchain_openai import ChatOpenAI

from langchain_openai import OpenAIEmbeddings

from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os

load_dotenv()

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY"
)

# =========================
# LOAD VECTOR DB
# =========================

embeddings = OpenAIEmbeddings(
    api_key=OPENAI_API_KEY
)

db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever()

# =========================
# QUESTION
# =========================

question = "Do flights over 2000 need approval?"

# =========================
# RETRIEVE DOCS
# =========================

docs = retriever.invoke(question)

context = "\n".join(
    [d.page_content for d in docs]
)

print("\n=== RETRIEVED CONTEXT ===")
print(context)

# =========================
# LLM
# =========================

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    api_key=OPENAI_API_KEY
)

prompt = f"""
Answer ONLY using the context.

Context:
{context}

Question:
{question}
"""

response = llm.invoke(prompt)

print("\n=== ANSWER ===")
print(response.content)