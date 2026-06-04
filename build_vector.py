from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings

from langchain_community.vectorstores import FAISS


from dotenv import load_dotenv
import os

load_dotenv()

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY"
)

# =========================
# LOAD DOCUMENT
# =========================

loader = TextLoader(
    "docs/expense_policy.txt"
)

documents = loader.load()

# =========================
# SPLIT DOCUMENTS
# =========================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

chunks = splitter.split_documents(
    documents
)

# =========================
# EMBEDDINGS
# =========================

embeddings = OpenAIEmbeddings(
    api_key=OPENAI_API_KEY
)

# =========================
# VECTOR STORE
# =========================

db = FAISS.from_documents(
    chunks,
    embeddings
)

db.save_local("faiss_index")

print("Vector DB Created")