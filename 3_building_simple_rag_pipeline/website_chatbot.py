from dotenv import load_dotenv
import os
import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
import numpy as np
import tempfile

# Keep import (Udemy tutorial), but we won't rely on it to read the file
from langchain_community.document_loaders import BSHTMLLoader  # noqa: F401

# PromptTemplate moved in newer langchain -> use langchain_core
from langchain_core.prompts import PromptTemplate

# Document type (needed since we construct Documents ourselves)
from langchain_core.documents import Document

# Memory import can vary by version; keep your tutorial style but add fallback
try:
    from langchain.memory import ConversationBufferMemory
except Exception:
    ConversationBufferMemory = None  # fallback handled below


# ----------------------------
# Configuration variables
# ----------------------------
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
MAX_TOKENS = 15000
MODEL_NAME = "gpt-4o-mini"
TEMPERATURE = 0.4

# Load .env from project root
load_dotenv()

# ----------------------------
# OpenAI API key
# ----------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    OPENAI_API_KEY = input("Please enter your OpenAI API key: ").strip()
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


# ----------------------------
# (Optional) scraping helpers (kept from your tutorial)
# ----------------------------
def scrape_website(url):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        )
    }
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        for script in soup(["script", "style"]):
            script.decompose()

        content = []
        for elem in soup.find_all(
            ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "span", "div"]
        ):
            if elem.text.strip():
                content.append(elem.text.strip())

        if not content:
            body = soup.find("body")
            if body:
                content = [body.get_text(separator="\n", strip=True)]

        if not content:
            print(
                "Warning: No content found. The website might have unusual structure "
                "or require JavaScript."
            )
            return []

        return content
    except requests.RequestException as e:
        print(f"Error scraping the website: {e}")
        return []


def clean_content(content_list):
    cleaned = [
        text
        for text in content_list
        if len(text) > 20
        and not any(
            item in text.lower()
            for item in ["sign up", "sign in", "cookie", "privacy policy"]
        )
    ]
    return cleaned


def fetch_html(url):
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        )
    }
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()

        # Force a safe decode path (avoids Windows charmap issues)
        return response.content.decode("utf-8", errors="ignore")

    except requests.RequestException as e:
        print(f"Error fetching the website: {e}")
        return None


def process_website(url):
    html_content = fetch_html(url)
    if not html_content:
        raise ValueError("No content could be fetched from the website.")

    temp_file_path = None  # define upfront

    try:
        # Write html to temp file in UTF-8 (safe on Windows)
        with tempfile.NamedTemporaryFile(
            mode="w",
            delete=False,
            suffix=".html",
            encoding="utf-8",
            errors="ignore",
        ) as temp_file:
            temp_file.write(html_content)
            temp_file_path = temp_file.name

        # IMPORTANT:
        # Some BSHTMLLoader versions open files using Windows default encoding (cp1252),
        # causing 'charmap' decode errors. So we read the file ourselves in UTF-8 and parse.
        with open(temp_file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_html = f.read()

        # Prefer lxml if installed, else html.parser (keeps behavior similar to loader fallback)
        try:
            soup = BeautifulSoup(raw_html, "lxml")
        except Exception:
            soup = BeautifulSoup(raw_html, "html.parser")

        # Remove script/style/noscript
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)

        # Create a LangChain Document (same downstream behavior)
        documents = [Document(page_content=text, metadata={"source": url})]

    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except Exception:
                pass

    print(f"\nNumber of documents loaded: {len(documents)}")
    if documents:
        print("Sample of loaded content:")
        print(documents[0].page_content[:200] + "...")
        print(f"Metadata: {documents[0].metadata}")

    text_splitter = CharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    texts = text_splitter.split_documents(documents)
    print(f"Number of text chunks after splitting: {len(texts)}")
    return texts


def print_sample_embeddings(texts, embeddings):
    if texts:
        sample_text = texts[0].page_content
        sample_embedding = embeddings.embed_query(sample_text)
        print("\nSample Text:")
        print(sample_text[:200] + "..." if len(sample_text) > 200 else sample_text)
        print("\nSample Embedding (first 10 dimensions):")
        print(np.array(sample_embedding[:10]))
        print(f"\nEmbedding shape: {np.array(sample_embedding).shape}")
    else:
        print("No texts available for embedding sample.")


# ----------------------------
# LLM setup (same behavior)
# ----------------------------
llm = ChatOpenAI(
    model=MODEL_NAME,
    temperature=TEMPERATURE,
    max_tokens=MAX_TOKENS,
)

# ----------------------------
# Prompt template (same as yours)
# ----------------------------
template = """Context: {context}

Question: {question}

Answer the question concisely based only on the given context. If the context doesn't contain relevant information, say "I don't have enough information to answer that question."

But, if the question is generic, then go ahead and answer the question, example what is a electric vehicle?
"""

PROMPT = PromptTemplate(template=template, input_variables=["context", "question"])

# ----------------------------
# Memory (keep tutorial style)
# ----------------------------
if ConversationBufferMemory is not None:
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
else:
    memory = None


# ----------------------------
# RetrievalQA Compatibility Wrapper
# (so your tutorial stays aligned even on new LangChain versions)
# ----------------------------
class RetrievalQACompat:
    """
    Minimal RetrievalQA-like object:
      - supports from_chain_type(...)
      - supports invoke({"query": ...})
      - returns {"result": "..."} to match tutorial output style
    """

    def __init__(self, llm, retriever, prompt, memory=None):
        self.llm = llm
        self.retriever = retriever
        self.prompt = prompt
        self.memory = memory

    @classmethod
    def from_chain_type(
        cls, llm, chain_type, retriever, memory=None, chain_type_kwargs=None, **kwargs
    ):
        if chain_type != "stuff":
            raise ValueError(
                "This tutorial-compatible wrapper only supports chain_type='stuff'."
            )

        prompt = None
        if chain_type_kwargs and "prompt" in chain_type_kwargs:
            prompt = chain_type_kwargs["prompt"]

        if prompt is None:
            raise ValueError(
                "PromptTemplate must be provided via chain_type_kwargs={'prompt': PROMPT}."
            )

        return cls(llm=llm, retriever=retriever, prompt=prompt, memory=memory)

    def _get_history_text(self):
        if not self.memory:
            return ""
        try:
            vars_ = self.memory.load_memory_variables({})
            hist = vars_.get("chat_history", [])
            lines = []
            for m in hist[-6:]:
                role = getattr(m, "type", m.__class__.__name__)
                content = getattr(m, "content", str(m))
                lines.append(f"{role}: {content}")
            return "\n".join(lines).strip()
        except Exception:
            return ""

    def invoke(self, inputs):
        query = inputs.get("query") or inputs.get("question") or ""
        query = str(query)

        docs = None
        try:
            docs = self.retriever.invoke(query)
        except Exception:
            try:
                docs = self.retriever.get_relevant_documents(query)
            except Exception:
                docs = []

        context = "\n\n".join(
            [getattr(d, "page_content", str(d)) for d in (docs or [])]
        )

        history_text = self._get_history_text()
        if history_text:
            context = context + "\n\n(Conversation so far)\n" + history_text

        final_prompt = self.prompt.format(context=context, question=query)

        resp = self.llm.invoke(final_prompt)
        answer = getattr(resp, "content", str(resp))

        if self.memory:
            try:
                self.memory.save_context({"input": query}, {"output": answer})
            except Exception:
                pass

        return {"result": answer}


def rag_pipeline(query, qa_chain, vectorstore):
    relevant_docs = vectorstore.similarity_search_with_score(query, k=3)

    print("\nTop 3 most relevant chunks:")
    context = ""
    for i, (doc, score) in enumerate(relevant_docs, 1):
        print(f"{i}. Relevance Score: {score:.4f}")
        print(f"   Content: {doc.page_content[:200]}...")
        print()
        context += doc.page_content + "\n\n"

    full_prompt = PROMPT.format(context=context, question=query)
    print("\nFull Prompt sent to the model:")
    print(full_prompt)
    print("\n" + "=" * 50 + "\n")

    response = qa_chain.invoke({"query": query})
    return response["result"]


if __name__ == "__main__":
    print("Welcome to the Enhanced Web Scraping RAG Pipeline.")

    while True:
        url = input(
            "Please enter the URL of the website you want to query (or 'quit' to exit): "
        ).strip()
        if url.lower() == "quit":
            print("Exiting the program. Goodbye!")
            break

        try:
            print("Processing website content...")
            texts = process_website(url)

            if not texts:
                print("No content found on the website. Please try a different URL.")
                continue

            print("Creating embeddings and vector store...")
            embeddings = OpenAIEmbeddings()

            print_sample_embeddings(texts, embeddings)

            vectorstore = FAISS.from_documents(texts, embeddings)

            qa = RetrievalQACompat.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vectorstore.as_retriever(),
                memory=memory,
                chain_type_kwargs={"prompt": PROMPT},
            )

            print("\nRAG Pipeline initialized. You can now enter your queries.")
            print("Enter 'new' to query a new website or 'quit' to exit the program.")

            while True:
                user_query = input("\nEnter your query: ").strip()
                if user_query.lower() == "quit":
                    print("Exiting the program. Goodbye!")
                    raise SystemExit
                elif user_query.lower() == "new":
                    break

                result = rag_pipeline(user_query, qa, vectorstore)
                print(f"RAG Response: {result}")

        except Exception as e:
            print(f"An error occurred: {e}")
            print("Please try a different URL or check your internet connection.")
