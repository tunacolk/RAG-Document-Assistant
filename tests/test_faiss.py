from rag.pdf_loader import PDFLoader
from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.vector_store import VectorStore

loader = PDFLoader("docs/okul.pdf")
pages = loader.load()

chunker = TextChunker()

chunks = chunker.split(pages)

texts = [c["text"] for c in chunks]

embedder = EmbeddingModel()

embeddings = embedder.encode(texts)

store = VectorStore(
    embeddings.shape[1]
)

store.add(
    embeddings,
    chunks
)

query = "devamsızlık"

query_embedding = embedder.encode([query])

results = store.search(
    query_embedding,
    k=3
)

for r in results:

    print("=" * 50)

    print("Score:", r["score"])

    print("Sayfa:", r["chunk"]["page"])

    print(r["chunk"]["text"][:400])