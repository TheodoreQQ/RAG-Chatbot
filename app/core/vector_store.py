import os
from typing import List
import requests
import chromadb
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from app.config import CHROMA_PATH, EMBEDDING_MODEL

class VectorStoreManager:
    def __init__(self):
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
        # 1. Embeddings dla Ollamy
        self.emb_ollama = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=self.ollama_base_url
        )
        # 2. Embeddings dla Gemini (opcjonalne – wymagane tylko z kluczem API)
        google_api_key = os.getenv("GOOGLE_API_KEY")
        self.emb_gemini = None
        if google_api_key:
            try:
                self.emb_gemini = GoogleGenerativeAIEmbeddings(
                    model="gemini-embedding-001",
                    google_api_key=google_api_key
                )
            except Exception as e:
                print(f"[WARNING] Błąd inicjalizacji embeddingów Gemini: {e}")

        chroma_host = os.getenv("CHROMA_HOST", None)
        chroma_port = int(os.getenv("CHROMA_PORT", 8000))

        if chroma_host:
            client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
        else:
            client = chromadb.PersistentClient(path=CHROMA_PATH)

        # kolekcja lokalna i opcjonalna kolekcja zapasowa
        self.store_ollama = Chroma(
            client=client,
            collection_name="docs_ollama",
            embedding_function=self.emb_ollama
        )
        self.store_gemini = None
        if self.emb_gemini:
            self.store_gemini = Chroma(
                client=client,
                collection_name="docs_gemini",
                embedding_function=self.emb_gemini
            )

    def add_documents(self, documents: List[Document]):
        try:
            requests.get(self.ollama_base_url, timeout=2)
        except Exception as e:
            raise RuntimeError(
                "Nie można dodać dokumentu: lokalna usługa Ollama jest niedostępna. "
                "Wgrywanie nowych plików zostało tymczasowo zablokowane, aby zachować spójność "
                "kolekcji wektorowych. Usuwanie istniejących dokumentów oraz czat działają normalnie."
            ) from e

        try:
            ollama_ids = self.store_ollama.add_documents(documents)
            print("Zapisano wektory w lokalnej kolekcji (docs_ollama).")
        except Exception as e:
            raise RuntimeError(f"Błąd wektoryzacji lokalnej: {e}") from e

        if self.store_gemini:
            try:
                self.store_gemini.add_documents(documents)
                print("Zapisano wektory w chmurowej kolekcji (docs_gemini).")
            except Exception as e:
                print("Błąd zapisu do kolekcji docs_gemini. Wycofywanie zmian z docs_ollama.")
                if ollama_ids:
                    try:
                        self.store_ollama.delete(ids=ollama_ids)
                    except Exception as err:
                        print(f"Nie udało się wycofać dokumentów z docs_ollama: {err}")
                            
                raise RuntimeError(
                    f"Błąd wektoryzacji w zapasowej kolekcji Gemini: {e}"
                ) from e

    def search(self, query: str, k: int = 15) -> List[Document]:
        try:
            requests.get(self.ollama_base_url, timeout=1.5)
            print("[INFO] Wyszukiwanie w wektorach: Ollama")
            retriever = self.store_ollama.as_retriever(search_kwargs={"k": k})
            return retriever.invoke(query)
        except Exception as e:
            if not self.store_gemini:
                raise Exception(
                    "Ollama jest niedostępna, a zapasowa kolekcja Gemini nie została skonfigurowana."
                ) from e
            print("[WARNING] Ollama wyłączona! Wyszukiwanie w wektorach: Gemini")
            retriever = self.store_gemini.as_retriever(search_kwargs={"k": k})
            return retriever.invoke(query)

    def delete_document(self, file_name: str) -> int:
        clean_filename = os.path.basename(file_name)
        deleted_count = 0 
        for store in (self.store_ollama, self.store_gemini):
            if store is None:
                continue
            existing = store.get(where={"source": clean_filename})
            ids = existing.get("ids") or []
            if ids:
                store.delete(ids=ids)
                deleted_count += len(ids)
        return deleted_count
