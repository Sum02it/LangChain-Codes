#generating embedding of the multiple documents using the gemini-embedding-001 model, we can use the embed_documents method of the GoogleGenerativeAIEmbeddings class to generate the embedding of the given documents
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

# Load environment variables
load_dotenv() # gemini ke api ke load kiya

#using this model to generate the embedding of the given text, we can use the gemini-embedding-001 model to generate the embedding of the given text
embedding = GoogleGenerativeAIEmbeddings(model= 'gemini-embedding-001', dimension=32)
# will get the 32 dimension embedding vector


#making a doc for the query
documents = ["What is the capital of Uttar Pradesh?", 
            "What is the capital of India?",
            "What is the capital of USA?"]
#generating the embedding of the given text
result = embedding.embed_documents(documents) # will get the embedding vectors for the documents
print(str(result)) # print the embedding vectors for the documents   
#converted the result into string