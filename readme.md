📄 Document Research Assistant

Document Research Assistant is a smart AI tool that helps you upload PDF files and ask questions directly from their content. It reads, understands, and answers from your documents using advanced AI models.

🧠 What It Does

Lets you upload one or more PDF documents

Reads and breaks the text into small searchable parts

Finds the most relevant information using AI

Answers your questions in simple language

Shows the source file for every answer

⚙️ How It Works

The app uses:

LangChain to connect AI tools together

Sentence Transformers to create embeddings

FAISS for searching information quickly

Groq LLM (LLaMA models) to generate answers

Streamlit for an easy user interface

You just upload a PDF, click Build Index, and then type your question.
The app instantly gives you an accurate answer with the source file name.

🧩 Features

✅ Upload PDFs easily
✅ Ask any question about the uploaded files
✅ Get quick, AI-generated answers
✅ See which file the answer came from
✅ Clean and simple Streamlit design

🗂️ Folder Overview
MyAssistant/
│
├─ app.py            → main application file
├─ .env              → stores your Groq API key
├─ requirements.txt  → list of libraries used
├─ uploads/          → folder for uploaded files
└─ .vectorstore/     → AI memory for document search
💡 Future Improvements

Add support for PPTs and Excel files

Summarize documents automatically

Add history chat and save previous queries

Deploy online using Streamlit Cloud

