from rag.pdf_loader import PDFLoader
from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.vector_store import VectorStore
import os


PDF_PATH = "docs/okul.pdf"
SAVE_DIR = "vector_db"


print("PDF okunuyor...")

loader = PDFLoader(PDF_PATH)
pages = loader.load()

print(f"{len(pages)} sayfa okundu.")

print("Chunk oluşturuluyor...")

chunker = TextChunker(
    chunk_size=500,
    chunk_overlap=100
)

chunks = chunker.split(pages)

print(f"{len(chunks)} chunk oluşturuldu.")

texts = [c["text"] for c in chunks]

print("Embedding oluşturuluyor...")

embedder = EmbeddingModel()

embeddings = embedder.encode(texts)

print("FAISS oluşturuluyor...")

store = VectorStore(
    embeddings.shape[1]
)

store.add(
    embeddings,
    chunks
)

os.makedirs(SAVE_DIR, exist_ok=True)

store.save(SAVE_DIR)

print("İşlem tamamlandı.")