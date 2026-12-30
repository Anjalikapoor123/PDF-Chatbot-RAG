from rag_engine import process_pdf, ask_question

pdf_path = "uploads/sample.pdf"

count = process_pdf(pdf_path)

print("PDF processed!")
print("Total chunks:", count)

question = input("Ask a question: ")

answer, pages = ask_question(
    question,
    "sample.pdf"
)

print("\nAnswer:", answer)
print("Source pages:", pages)