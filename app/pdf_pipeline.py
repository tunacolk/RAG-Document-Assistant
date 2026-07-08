from rag.pdf_loader import PDFLoader
from rag.chunker import TextChunker
from rag.embeddings import EmbeddingModel
from rag.vector_store import VectorStore



def create_index(pdf_files):


    print("📄 PDF'ler okunuyor...")


    all_pages = []


    for pdf in pdf_files:


        loader = PDFLoader(
            pdf["bytes"],
            pdf["filename"]
        )


        pages = loader.load()


        all_pages.extend(
            pages
        )


        print(
            pdf["filename"],
            "->",
            len(pages),
            "sayfa"
        )



    print(
        "Toplam sayfa:",
        len(all_pages)
    )



    print("✂️ Chunk oluşturuluyor...")


    chunker = TextChunker()


    chunks = chunker.split(
        all_pages
    )


    print(
        "Chunk:",
        len(chunks)
    )



    print("🧠 Embedding...")


    embedder = EmbeddingModel()


    texts = [
        c["text"]
        for c in chunks
    ]



    embeddings = embedder.encode(
        texts
    )



    store = VectorStore(
        embeddings.shape[1]
    )


    store.add(
        embeddings,
        chunks
    )


    print(
        "✅ Index hazır"
    )


    return store, embedder