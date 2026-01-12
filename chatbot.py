import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

class ChatbotManager:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en",
        device: str = "cpu",
        encode_kwargs: dict = {"normalize_embeddings": True},
        llm_model: str = "llama3.2",  # ✅ FIXED: Changed from "llama3.2:3b" to "llama3.2"
        llm_temperature: float = 0.7,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "vector_db",
    ):
        self.model_name = model_name
        self.device = device
        self.encode_kwargs = encode_kwargs
        self.llm_model = llm_model
        self.llm_temperature = llm_temperature
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name

        # 1. Initialize Embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
            encode_kwargs=self.encode_kwargs,
        )

        # 2. Initialize LLM
        self.llm = ChatOllama(
            model=self.llm_model,
            temperature=self.llm_temperature,
        )

        # 3. Initialize Vector DB
        try:
            client = QdrantClient(url=self.qdrant_url, prefer_grpc=False)
            
            # Verify collection exists
            collections = client.get_collections()
            collection_names = [c.name for c in collections.collections]

            if self.collection_name not in collection_names:
                st.error(f"⚠️ Collection '{self.collection_name}' not found. Please create embeddings first.")
                self.db = None
                self.chain = None
                return

            # Use QdrantVectorStore from langchain-qdrant
            self.db = QdrantVectorStore.from_existing_collection(
                embedding=self.embeddings,
                collection_name=self.collection_name,
                url=self.qdrant_url,
                prefer_grpc=False
            )

        except Exception as e:
            st.error(f"❌ Connection Error: {e}")
            self.db = None
            self.chain = None
            return

        # 4. Set up the Chain
        self.prompt_template = """Use the following pieces of information to answer the user's question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}
Question: {question}

Only return the helpful answer. Answer must be detailed and well explained.
Helpful answer:
"""
        
        self.prompt = PromptTemplate(
            template=self.prompt_template,
            input_variables=['context', 'question']
        )

        # Create Retriever
        self.retriever = self.db.as_retriever(search_kwargs={"k": 3})

        # Create RAG Chain
        self.chain = (
            {"context": self.retriever | (lambda docs: "\n\n".join(doc.page_content for doc in docs)),
             "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def get_response(self, query: str) -> str:
        if not self.db or not self.chain:
            return "⚠️ Database not initialized. Please create embeddings first."
        
        try:
            return self.chain.invoke(query)
        except Exception as e:
            st.error(f"⚠️ Chat error: {str(e)}")
            return "⚠️ Error processing your question. Ensure Docker is running."