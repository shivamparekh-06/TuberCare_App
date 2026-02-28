import uuid
import streamlit as st
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv 


from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from deep_translator import GoogleTranslator

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


load_dotenv()
parser=StrOutputParser()

llm=HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-Instruct-v0.2",task='text-generation',max_new_tokens=1000,temperature=0.5)
model=ChatHuggingFace(llm=llm)

embedding_model=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

# load knowledge base
loader=TextLoader('agriculture.txt')
docs=loader.load()

# split text
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

#vector DB
db = FAISS.from_documents(chunks, embedding_model)

# retriever
retriever = db.as_retriever(search_type="mmr",search_kwargs={"k": 3,"lambda_mult":0.5})

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the question considering chat history"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

query_rewriter = contextualize_q_prompt | model

def rewrite_query(user_query, chat_history):
    response = query_rewriter.invoke({
        "input": user_query,
        "chat_history": chat_history
    })
    return response.content

def retrieve_docs(user_query, chat_history):
    rewritten = rewrite_query(user_query, chat_history)
    docs = retriever.invoke(rewritten)
    MAX_CHARS = 1000
    context = "\n".join([d.page_content for d in docs])
    return context[:MAX_CHARS]


qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     """You are a friendly agriculture assistant helping farmers.

    Rules:
    - Answer in simple, conversational style like ChatGPT.
    - Use the provided context to answer.
    - If context is insufficient, say: "I don’t know based on available information."
    - Give practical farmer advice (treatment, prevention, fertilizer if relevant).
    - Keep answer short and clear.
    - End response politely with a helpful closing sentence.

    Context:
    {context}
    """),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
    ])

question_answer_chain =qa_prompt | model

from langchain_core.runnables import RunnableLambda

def rag_func(inputs):
    query = inputs["input"]
    chat_history = inputs.get("chat_history", [])

    context = retrieve_docs(query, chat_history)

    
    response = question_answer_chain.invoke({
        "input": query,
        "context": context,
        "chat_history": chat_history
    })

    return {"answer": str(response.content)}

rag_chain = RunnableLambda(rag_func)

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

conv_chain = RunnableWithMessageHistory(
    runnable=rag_chain,
    get_session_history=get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)


# QA chain
def generate_advice(disease):
    query = f"Provide farmer-friendly diagnosis treatment prevention fertilizer advice for {disease} potato disease"
    
    st.write("DEBUG disease passed:", disease)

    docs = retriever.invoke(query)

    context = "\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_template("""
    You are an intelligent agriculture AI advisor helping farmers manage potato diseases or poteto healthy.
                                              
    IMPORTANT:
    - The detected disease is: {disease}
    - Answer ONLY about this disease
    - If context contains other diseases → IGNORE them                                
   
    Knowledge Context:
    {context}
                                                
    Generate a concise farmer-friendly response (150–250 words) in markdown format.

    Structure the answer using these sections:

    ### 1. Disease Summary
    - Explain the disease in 2 simple lines.

    ### 2. Key Symptoms
    - 4–6 short bullet points of visible symptoms farmers can easily identify.

    ### 3. Causes
    - 3–4 bullets explaining pathogen and favorable conditions.

    ### 4. Treatment (Immediate Action)
    - 4–6 actionable steps farmers should take now.
    - Include fungicide or bio-control suggestions if mentioned in context.

    ### 5. Fertilizer & Nutrient Advice
    - 2–3 practical fertilizer recommendations.

    ### 6. Prevention (Future Protection)
    - 4–6 bullet points for preventing disease next season.

    ### 7. Farmer Tip
    - One short practical tip for early detection or crop protection.
    
    ### 8.Sources:
    - <source1>
    - <source2>


    Rules:
    - Use simple farmer-friendly language
    - Avoid long explanations or scientific jargon
    - Do not exceed 250 words
    - Focus on actionable guidance
    - Do not hallucinate beyond provided context
    - Use bullet points for readability
    """
    )


    chain=prompt | model | parser
    responce=chain.invoke({'disease':disease,'context':context})
    return responce


#conversation_chatbot:
def chat_local(user_input, disease,target_lang):

    # Gujarati → English
    eng = GoogleTranslator(source='auto', target='en').translate(user_input)

    query = f"Disease: {disease}. Farmer question: {eng}"

    # Conversational RAG
    response= conv_chain.invoke(
    {"input": query},
    config={"configurable": {"session_id": st.session_state.get("session_id", "user1")}}
    )

    response_en = response["answer"]

        # English → selected language
    if target_lang != "en":
        response_local = GoogleTranslator(source='en', target=target_lang).translate(response_en)
    else:
        response_local = response_en

    return response_local