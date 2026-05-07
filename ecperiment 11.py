from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from transformers import pipeline

text = """
Artificial Intelligence is transforming industries like healthcare, finance, and education.
Machine Learning is a subset of AI that focuses on learning patterns from data.
Deep Learning uses neural networks with multiple layers.
"""

splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=20)
docs = splitter.create_documents([text])

embeddings = HuggingFaceEmbeddings()

db = FAISS.from_documents(docs, embeddings)

query = "What is Machine Learning?"
retrieved_docs = db.similarity_search(query, k=2)

generator = pipeline("text-generation", model="gpt2")

context = " ".join([doc.page_content for doc in retrieved_docs])

prompt = f"Answer the question based on context:\n{context}\nQuestion: {query}\nAnswer:"

output = generator(prompt, max_new_tokens=50)

print("Generated Answer:\n", output[0]['generated_text'])
