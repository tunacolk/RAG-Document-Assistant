from rag.pdf_loader import PDFLoader

loader = PDFLoader("docs/okul.pdf")

pages = loader.load()

print(f"Toplam Sayfa: {len(pages)}")
print("=" * 50)

for page in pages[:2]:
    print(f"Sayfa: {page['page']}")
    print(page["text"][:300])
    print("-" * 50)