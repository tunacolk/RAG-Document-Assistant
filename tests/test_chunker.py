from rag.pdf_loader import PDFLoader
from rag.chunker import TextChunker

loader = PDFLoader("docs/okul.pdf")
pages = loader.load()

chunker = TextChunker()

chunks = chunker.split(pages)

print("Toplam Chunk:", len(chunks))

print("=" * 50)

print(chunks[0]["text"])

print("=" * 50)

print(chunks[1]["text"])