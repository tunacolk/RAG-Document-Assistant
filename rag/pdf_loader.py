import fitz


class PDFLoader:

    def __init__(self, pdf_bytes, filename):

        self.pdf_bytes = pdf_bytes
        self.filename = filename


    def load(self):

        doc = fitz.open(
            stream=self.pdf_bytes,
            filetype="pdf"
        )


        pages = []


        for page_number, page in enumerate(doc):

            text = page.get_text()


            pages.append(
                {
                    "source": self.filename,
                    "page": page_number + 1,
                    "text": text
                }
            )


        return pages