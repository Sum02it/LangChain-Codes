#we are downloading a sentence transformer model from huggingface and using it to generate the embedding of the given text
from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2") # here we are using the sentence transformer model from huggingface to generate the embedding of the given text

text = "What is the capital of Uttar Pradesh?"
result = embedding.embed_query(text)
#print(str(result)) # print the embedding vector for the given text

print("Embedding dimensions:", len(result))
print("Data type:", type(result))

#same can be done for multiple documents, we can use the embed_documents method of the HuggingFaceEmbeddings class to generate the embedding of the given documents
documents = ["What is the capital of Uttar Pradesh?", 
            "What is the capital of India?",   
            "What is the capital of USA?"]
result = embedding.embed_documents(documents)
#print(str(result)) # print the embedding vectors for the documents

print("Embedding dimensions:", len(result))
print("Data type:", type(result))   