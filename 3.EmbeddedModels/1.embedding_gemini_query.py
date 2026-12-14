from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

# Load environment variables
load_dotenv() # gemini ke api ke load kiya

#using this model to generate the embedding of the given text, we can use the gemini-embedding-001 model to generate the embedding of the given text
embedding = GoogleGenerativeAIEmbeddings(model= 'gemini-embedding-001', dimension=32)
# will get the 32 dimension embedding vector

#generating the embedding of the given text
result = embedding.embed_query("What is the capital of Uttar Pradesh?") # will get the embedding vector for the query
print(result) # print the embedding vector for the query