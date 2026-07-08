from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextChunker:

    def __init__(
        self,
        chunk_size=500,
        chunk_overlap=100
    ):

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

    def split(self, pages):

        chunks = []

        for page in pages:

            texts = self.splitter.split_text(page["text"])

            for i, text in enumerate(texts):

                chunks.append(
                    {
                        "chunk_id": len(chunks),
                        "page": page["page"],
                        "source": page["source"],
                        "text": text
                    }
                )

        return chunks