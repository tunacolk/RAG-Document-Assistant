from rag.pdf_loader import PDFLoader
from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel

loader = PDFLoader("docs/okul.pdf")
pages = loader.load()

chunker = TextChunker()
chunks = chunker.split(pages)

texts = [chunk["text"] for chunk in chunks]

embedder = EmbeddingModel()

vectors = embedder.encode(texts)

print("Chunk Sayısı:", len(chunks))
print("Embedding Shape:", vectors.shape)