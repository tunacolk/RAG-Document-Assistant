import gradio as gr

from app.pdf_pipeline import create_index

from rag.llm import GroqLLM

from rag.reranker import Reranker

llm = GroqLLM()


store = None
embedder = None
reranker = Reranker()


def upload_pdf(files):

    global store
    global embedder


    if files is None:

        return "PDF seçilmedi"



    paths = []


    for file in files:

        paths.append(
            file.name
        )



    store, embedder = create_index(
        paths
    )


    return (
        f"✅ {len(paths)} PDF hazırlandı."
    )





def chat(message, history):


    global store
    global embedder


    if store is None:

        return (
            "Önce PDF yükleyin."
        )


    try:


        query_embedding = embedder.encode(
            [message]
        )


        results = store.search(
            query_embedding,
            k=10
        )

        results = reranker.rerank(
            message,
            results,
            top_k=3
        )


        context = ""

        sources = []



        for r in results:


            chunk = r["chunk"]


            context += (
                chunk["text"]
                + "\n\n"
            )


            sources.append(
                f"{chunk['source']} "
                f"(Sayfa {chunk['page']})"
            )



        prompt = f"""
Sen doküman asistanısın.

Kurallar:

- Sadece verilen dokümanları kullan.
- Bilgi uydurma.
- Kısa cevap ver.


Doküman:

{context}


Soru:

{message}


Cevap:
"""



        answer = llm.generate(
            prompt
        )


        answer += "\n\n📚 Kaynaklar:\n\n"


        for i, r in enumerate(results, 1):


            chunk = r["chunk"]


            answer += (
        f"{i}. "
        f"{chunk['source']}\n"
            )


            answer += (
        f"   Sayfa: {chunk['page']}\n"
            )


            if "rerank_score" in r:

                answer += (
            f"   Rerank Skoru: "
            f"{r['rerank_score']:.3f}\n"
                )


        answer += (
        "   Önizleme: "
        + chunk["text"][:150]
        .replace("\n"," ")
        + "...\n\n"
        )



        return answer



    except Exception as e:

        return (
            f"Hata: {e}"
        )





with gr.Blocks() as demo:


    gr.Markdown(
        "# 📄 RAG Document Assistant"
    )


    pdf = gr.File(
        label="PDF dosyaları yükle",
        file_types=[".pdf"],
        file_count="multiple"
    )


    status = gr.Textbox(
        label="Durum"
    )


    pdf.upload(
        upload_pdf,
        inputs=pdf,
        outputs=status
    )



    gr.ChatInterface(
        fn=chat
    )



demo.launch()