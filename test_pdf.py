from backend.services.pdf_service import extract_text_from_pdf
#we want to use the function written in pdf_service.py inside our test_pdf.py file.
pdf_path = "uploads/sample.pdf"  #stores the location of our PDF file.

pages = extract_text_from_pdf(pdf_path)  #It calls the PDF extraction function and stores its returned data in pages.

print("PDF successfully processed!")

for page in pages:
    print("\nPage:", page["page_number"])
    print("Extracted Text:", page["text"])
    # print(page["text"])