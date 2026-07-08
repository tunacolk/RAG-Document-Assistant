import gradio as gr
import requests


API_URL = "http://127.0.0.1:8000"



def upload_files(files):

    if files is None:
        return "PDF seçilmedi."


    file_list = []


    for file in files:

        file_list.append(
            (
                "files",
                (
                    file.name,
                    open(file.name, "rb"),
                    "application/pdf"
                )
            )
        )


    response = requests.post(
        f"{API_URL}/upload",
        files=file_list
    )


    if response.status_code == 200:

        data = response.json()

        return (
            f"✅ {data['count']} doküman indexlendi."
        )


    return (
        f"Hata: {response.text}"
    )





def ask_question(message, history):


    response = requests.post(
        f"{API_URL}/ask",
        params={
            "question":message
        }
    )


    if response.status_code != 200:

        return response.text



    data=response.json()


    answer=data["answer"]



    answer += "\n\n📚 Kaynaklar:\n"


    for s in data["sources"]:

        answer += (
            f"- {s['file']} "
            f"(Sayfa {s['page']})\n"
        )


    return answer





with gr.Blocks() as demo:


    gr.Markdown(
        """
        # 📄 RAG Assistant
        
        Multi Document RAG System
        """
    )


    pdfs = gr.File(
        label="PDF yükle",
        file_types=[".pdf"],
        file_count="multiple"
    )


    status = gr.Textbox(
        label="Durum"
    )


    pdfs.upload(
        upload_files,
        inputs=pdfs,
        outputs=status
    )



    gr.ChatInterface(
        fn=ask_question
    )



demo.launch()