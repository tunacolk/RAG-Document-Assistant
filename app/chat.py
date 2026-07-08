from rag.embeddings import EmbeddingModel
from rag.vector_store import VectorStore
from rag.llm import GroqLLM

embedder = EmbeddingModel()
store = VectorStore(384)
store.load("vector_db")

llm = GroqLLM()

print("RAG Hazır.\n")

while True:

    query = input("Soru: ")

    if query.lower() == "q":
        break

    # Sorgunun embedding'i
    query_embedding = embedder.encode([query])

    # En alakalı chunklar
    results = store.search(query_embedding, k=3)

    # LLM'e gönderilecek context
    context = ""

    for r in results:
        context += f"(Sayfa {r['chunk']['page']})\n"
        context += r["chunk"]["text"]
        context += "\n\n"

prompt = f"""
Sen Kocaeli Üniversitesi yönetmeliği hakkında soru cevaplayan bir asistansın.

Kurallar:
- Yalnızca aşağıdaki dokümanı kullan.
- Bilgi uydurma.
- Cevabı kısa ve anlaşılır yaz.
- Yönetmelikte madde numarası varsa belirt.

Doküman:

{context}

Soru:

{query}

Cevap:
"""

answer = llm.generate(prompt)

print("\n" + "=" * 60)
print("🤖 Cevap:\n")
print(answer)

print("\n📚 Kaynaklar:")

for r in results:
        print(f"- Sayfa {r['chunk']['page']}  (Score: {r['score']:.3f})")

print("=" * 60 + "\n")