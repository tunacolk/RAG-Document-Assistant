from fastapi import FastAPI, UploadFile, File

from app.pdf_pipeline import create_index

from rag.reranker import Reranker
from rag.llm import GroqLLM


from rag.embeddings import EmbeddingModel


app = FastAPI(
    title="RAG API",
    description="Multi Document RAG Assistant"
)



store = None
embedder = None


llm = GroqLLM()

reranker = Reranker()



@app.get("/")
def home():

    return {
        "status":"RAG API running"
    }



@app.post("/upload")
async def upload_pdf(
    files:list[UploadFile]=File(...)
):

    global store
    global embedder


    pdf_files = []


    for file in files:


        content = await file.read()


        pdf_files.append(
            {
                "filename": file.filename,
                "bytes": content
            }
        )



    store, embedder = create_index(
        pdf_files
    )


    return {

        "message":
        "Documents indexed",

        "count":
        len(pdf_files)

    }




@app.post("/ask")
def ask(
    question:str
):

    if store is None:

        return {
            "error":
            "Upload documents first"
        }



    query_embedding = embedder.encode(
        [question]
    )


    results = store.search(
        query_embedding,
        k=10
    )


    results = reranker.rerank(
        question,
        results,
        top_k=3
    )



    context=""


    sources=[]



    for r in results:

        c=r["chunk"]


        context += c["text"]+"\n"


        sources.append(
            {
            "file":c["source"],
            "page":c["page"]
            }
        )



    prompt=f"""

Doküman:

{context}


Soru:

{question}


Cevap:
"""



    answer=llm.generate(
        prompt
    )



    return {

        "answer":answer,

        "sources":sources

    }