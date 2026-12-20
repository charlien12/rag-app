
import os
import subprocess
from pathlib import Path

# SECURITY ISSUE 1: Hardcoded fake credential
API_TOKEN = "ghp_TEST_ONLY_NOT_A_REAL_TOKEN_123456"

BASE_DIR = Path("./uploads")


# SECURITY ISSUE 2: SQL Injection
def find_user(cursor, user_id):
    query = f"SELECT id, email FROM users WHERE id = {user_id}"
    cursor.execute(query)
    return cursor.fetchone()


# SECURITY ISSUE 3: Command Injection
def run_diagnostic(host):
    subprocess.run(
        f"ping {host}",
        shell=True,
        check=False
    )


# SECURITY ISSUE 4: Path Traversal
def read_upload(filename):
    file_path = BASE_DIR / filename
    return file_path.read_text(encoding="utf-8")


# BUG 1: IndexError when users list is empty
def get_first_user(users):
    return users[0]


# BUG 2: Missing null and key validation
def format_user_email(user):
    return user["email"].strip().lower()


# CODE QUALITY ISSUE: Duplicated logic
def format_customer_email(customer):
    return customer["email"].strip().lower()


# BUG 3: Division by zero
def calculate_average(total, count):
    return total / count


# CODE QUALITY ISSUE: Repeated implementation
def calculate_tax_for_product(price):
    tax = price * 0.18
    return price + tax


def calculate_tax_for_service(price):
    tax = price * 0.18
    return price + tax


# import os
# import streamlit as st
# from dotenv import load_dotenv
# #test file
# from langchain_community.document_loaders import WebBaseLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_google_genai import (
#     GoogleGenerativeAIEmbeddings,
#     ChatGoogleGenerativeAI
# )
# from langchain_community.vectorstores import Chroma
# from langchain_core.runnables import RunnableLambda, RunnablePassthrough
# from langchain_core.output_parsers import StrOutputParser
# from langchain_classic import hub

# # --------------------------------------------------
# # ENV SETUP
# # --------------------------------------------------
# load_dotenv()
# GOOGLE_API_KEY = os.getenv("API_KEY")

# # --------------------------------------------------
# # STREAMLIT CONFIG
# # --------------------------------------------------
# st.set_page_config(
#     page_title="RAG Web Q&A",
#     layout="wide"
# )

# st.title("🔗 Web-based RAG Question Answering")
# st.write("Paste a website URL, index it, and ask questions using Gemini + LangChain")

# # --------------------------------------------------
# # SESSION STATE
# # --------------------------------------------------
# if "vectorstore" not in st.session_state:
#     st.session_state.vectorstore = None

# # --------------------------------------------------
# # SIDEBAR – WEBSITE INGESTION
# # --------------------------------------------------
# st.sidebar.header("📥 Website Indexing")

# url = st.sidebar.text_input(
#     "Enter Website URL",
#     placeholder="https://docs.langchain.com/oss/python/langchain/overview"
# )

# index_button = st.sidebar.button("Index Website")

# # --------------------------------------------------
# # INDEXING LOGIC
# # --------------------------------------------------
# if index_button and url:
#     with st.spinner("Loading and indexing website..."):

#         # Load website
#         loader = WebBaseLoader(web_paths=[url])
#         docs = loader.load()

#         # Chunking
#         text_splitter = RecursiveCharacterTextSplitter(
#             chunk_size=1000,
#             chunk_overlap=200
#         )
#         texts = text_splitter.split_documents(docs)

#         # Embeddings
#         embeddings = GoogleGenerativeAIEmbeddings(
#             model="gemini-embedding-001",
#             google_api_key=GOOGLE_API_KEY
#         )

#         # Vector Store
#         vectorstore = Chroma.from_documents(
#             documents=texts,
#             embedding=embeddings,
#             persist_directory="chroma_db"
#         )
#         vectorstore.persist()

#         st.session_state.vectorstore = vectorstore

#     st.sidebar.success(f"Indexed {len(texts)} chunks successfully!")

# # --------------------------------------------------
# # QUESTION ANSWERING UI
# # --------------------------------------------------
# st.header("💬 Ask a Question")

# question = st.text_input(
#     "Enter your question",
#     placeholder="What is LangChain?"
# )

# ask_button = st.button("Get Answer")

# # --------------------------------------------------
# # RAG CHAIN
# # --------------------------------------------------
# def format_docs(docs):
#     return "\n\n".join(doc.page_content for doc in docs)

# if ask_button:
#     if not st.session_state.vectorstore:
#         st.warning("Please index a website first.")
#     elif not question.strip():
#         st.warning("Please enter a question.")
#     else:
#         with st.spinner("Generating answer..."):

#             retriever = st.session_state.vectorstore.as_retriever(
#                 search_kwargs={"k": 4}
#             )

#             prompt = hub.pull("rlm/rag-prompt")

#             llm = ChatGoogleGenerativeAI(
#                 model="gemini-2.5-flash",
#                 google_api_key=GOOGLE_API_KEY,
#                 temperature=0.1,
#             )

#             rag_chain = (
#                 {
#                     "context": retriever | RunnableLambda(format_docs),
#                     "question": RunnablePassthrough(),
#                 }
#                 | prompt
#                 | llm
#                 | StrOutputParser()
#             )

#             answer = rag_chain.invoke(question)

#         st.subheader("✅ Answer")
#         st.write(answer)
