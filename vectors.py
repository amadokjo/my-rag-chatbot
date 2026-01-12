import os
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
# ✅ NEW: Import from the official separate package
from langchain_qdrant import QdrantVectorStore
import streamlit as st

class EmbeddingsManager:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en",
        device: str = "cpu",
        encode_kwargs: dict = {"normalize_embeddings": True},
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "vector_db",
    ):
        self.model_name = model_name
        self.device = device
        self.encode_kwargs = encode_kwargs
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name

        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device},
            encode_kwargs=self.encode_kwargs,
        )
        
        self.client = QdrantClient(url=self.qdrant_url, prefer_grpc=False)

    def create_embeddings(self, pdf_path: str):
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"The file {pdf_path} does not exist.")

        # Load and split PDF
        loader = UnstructuredPDFLoader(pdf_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=250)
        splits = text_splitter.split_documents(docs)

        if not splits:
            raise ValueError("No text chunks created from PDF.")

        try:
            # Check if collection exists, create if not
            collections = self.client.get_collections()
            collection_names = [c.name for c in collections.collections]
            
            if self.collection_name not in collection_names:
                # Create collection with correct dimensions
                dim = len(self.embeddings.embed_query("test"))
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={"size": dim, "distance": "Cosine"}
                )
                if 'st' in globals():
                    st.success(f"✅ Created collection '{self.collection_name}'")

            # ✅ FIXED: Use QdrantVectorStore from langchain_qdrant
            # Note: The argument is now 'embedding' (singular), not 'embeddings'
            qdrant = QdrantVectorStore(
                client=self.client,
                collection_name=self.collection_name,
                embedding=self.embeddings,
            )
            qdrant.add_documents(splits)
            
        except Exception as e:
            raise ConnectionError(f"Qdrant error: {str(e)}")

        return "✅ Vector embeddings successfully stored in Qdrant!"