import os
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.llms import HuggingFacePipeline
from transformers import pipeline


class RAGEngine:
    def __init__(self, persist_directory="chroma_db"):
        # Local HuggingFace embeddings
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Setup vectorstore
        self.persist_directory = persist_directory
        os.makedirs(self.persist_directory, exist_ok=True)
        self.vectorstore = Chroma(
            collection_name="default",
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )

        # Local LLM (small distilled model for QA & summarization)
        generator = pipeline("text2text-generation", model="google/flan-t5-small")
        self.llm = HuggingFacePipeline(pipeline=generator)

    def add_document(self, filepath: str):
        """Load and store documents in Chroma"""
        if filepath.endswith(".pdf"):
            loader = PyPDFLoader(filepath)
        else:
            loader = TextLoader(filepath)

        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)

        self.vectorstore.add_documents(chunks)
        self.vectorstore.persist()

    def answer_question(self, question: str) -> str:
        """Retrieve docs + generate answer"""
        retriever = self.vectorstore.as_retriever()
        docs = retriever.get_relevant_documents(question)

        context = "\n".join([d.page_content for d in docs])
        prompt = f"Answer the question based on the context:\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
        return self.llm(prompt)

    def summarize_documents(self) -> str:
        """Summarize all docs in DB"""
        retriever = self.vectorstore.as_retriever()
        docs = retriever.get_relevant_documents("summary")
        text = "\n".join([d.page_content for d in docs])

        prompt = f"Summarize the following document:\n\n{text}\n\nSummary:"
        return self.llm(prompt)
