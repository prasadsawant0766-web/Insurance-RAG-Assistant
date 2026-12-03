# InsureAI — Insurance Policy Q&A Assistant using RAG

InsureAI lets a user upload an insurance policy PDF and ask questions about it. It retrieves relevant passages using embeddings + FAISS and sends only those passages to an LLM to generate a grounded answer.

## Features
- Upload a text-based insurance policy PDF
- Extract text page by page
- Split text into overlapping chunks
- Create embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Store/search vectors with FAISS
- Generate answers with Groq (`openai/gpt-oss-20b`)
- Display retrieved passages and page numbers
- Respond when the answer is not found in the uploaded document

## Tech stack
Python, Streamlit, pypdf, Sentence Transformers, FAISS, NumPy, Groq API.

## Run locally (Windows PowerShell)
1. Install Python 3.10 or newer.
2. Open this project folder in VS Code.
3. Create and activate a virtual environment:

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start the application:

   ```powershell
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually http://localhost:8501).
7. Paste your Groq API key into the password field in the sidebar. Create a key at https://console.groq.com/keys.
8. Upload a policy PDF and ask questions.

The first run downloads the embedding model, so it may take a few minutes depending on your internet connection.

## Sample data
`sample_data/sample_health_insurance_policy.pdf` is a fictional policy created only for software demonstration and testing. It is not a real insurance product and must not be used to make insurance decisions.

## Test questions
1. What is the base sum insured?
2. What is the waiting period for pre-existing diseases?
3. Are day-care procedures covered?
4. What documents are required for a reimbursement claim?
5. Is maternity covered?
6. Is cosmetic surgery covered?
7. Does the policy cover dental treatment?
8. Is ambulance cover available?
9. What is the claim intimation time?
10. Does the policy cover international treatment?

Record the actual answers produced by your running app and note whether each answer is supported by the PDF.

## RAG pipeline
PDF → Text extraction → Chunking → Embeddings → FAISS vector search → Retrieved context + user question → LLM answer.

## AI-use disclosure
Generative AI tools were used for development assistance, code explanation, and documentation. The application uses a Groq-hosted language model to answer questions from retrieved policy text.

## Important
- Never commit API keys or passwords.
- Do not upload policy PDFs containing personal information.
- Share a policy PDF in GitHub only if redistribution is permitted.
- This is an educational document assistant, not insurance, legal, or financial advice.
