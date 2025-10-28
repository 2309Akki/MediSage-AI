import pandas as pd
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from rag.ivis_chat_interface import call_ivis_gpt

# Load and preprocess medical FAQ
def load_medical_docs(path):
    df = pd.read_csv(path)
    docs = df.apply(lambda row: f"Q: {row['question']}\nA: {row['answer']}", axis=1).tolist()
    return docs

# Initialize FAISS vector store
def get_vectorstore(documents):
    splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.create_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

# Retrieve relevant context
def retrieve_context(query, vectorstore, k=2):
    results = vectorstore.similarity_search(query, k=k)
    return "\n".join([doc.page_content for doc in results])

# Main RAG interaction function with patient context
def ask_medical_bot(user_query, vectorstore, patient_profile=None, chat_history=None):
    # Get FAQ context
    faq_context = retrieve_context(user_query, vectorstore)
    
    # Build patient context
    patient_context = ""
    if patient_profile:
        patient_context = f"""
Patient Information:
- Age: {patient_profile.get('age', 'N/A')}
- Gender: {patient_profile.get('gender', 'N/A')}
- Blood Type: {patient_profile.get('blood_type', 'N/A')}
- Medical Conditions: {patient_profile.get('medical_condition', 'N/A')}
- Current Treatments: {patient_profile.get('treatments', 'N/A')}
"""
    
    # Build chat history context
    history_context = ""
    if chat_history and len(chat_history) > 0:
        history_context = "\nRecent Conversation:\n"
        for msg, resp, _ in chat_history[-3:]:  # Last 3 exchanges
            history_context += f"User: {msg}\nBot: {resp}\n"
    
    prompt = f"""
You are a helpful surgery assistant chatbot with knowledge of the patient's medical history. 
Provide personalized, empathetic responses based on the patient's profile.

Relevant Medical Knowledge:
{faq_context}

{patient_context}

{history_context}

User: {user_query}

Provide a helpful, accurate, and compassionate answer. If the question is about the patient's specific condition, 
reference their medical history. Always remind users to consult their healthcare provider for medical decisions.

Answer:"""
    
    return call_ivis_gpt(prompt)