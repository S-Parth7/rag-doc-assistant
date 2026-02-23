from langchain_community.embeddings import HuggingFaceEmbeddings
#from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama

def get_rag_chain():
    #embeddings = OpenAIEmbeddings()
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectordb = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )

    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    llm = ChatOllama(model="mistral:7b", temperature=0)

    def answer_question(query:str):
        docs = retriever.invoke(query)

        context_parts = []
        sources = []

        for i, doc in enumerate(docs):
            context_parts.append(f"Source {i+1}:\n{doc.page_content}")
            sources.append(doc.metadata.get("source", "unknown"))

        context = "\n\n".join(context_parts)

        prompt = f"""
        You are an assistant that answers questions using the provided context.

        Rules:
        - Only use the provided context
        -If the answer is not in the context, say "I don't know based on the provided documents."
        -Cite sources like [Source 1, Source 2]


        Context:
        {context}

        Question:
        {query}

        Answer:
        """

        response = llm.invoke(prompt)
        return {
            "answer" : response.content,
            "sources" : sources
        }
    return answer_question

