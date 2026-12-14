#in this file, we will have multple docs and we will give some query and try ti find from which doc it belongs
#using the similarity score to find the doc from which the query belongs, we will use the cosine similarity score to find the doc from which the query belongs

#generating embedding of the multiple documents using the gemini-embedding-001 model, we can use the embed_documents method of the GoogleGenerativeAIEmbeddings class to generate the embedding of the given documents
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity # for finding the similary between the vectors, the least angle between the vectors is most similar
import numpy as np

# Load environment variables
load_dotenv() # gemini ke api ke load kiya

#now create an embedding
embedding = GoogleGenerativeAIEmbeddings(model= 'gemini-embedding-001', dimension=300)

document = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = 'tell me about Bumrah' # query for which we want to find the most similar document

#generating the embedding of the given documents
document_embeddings = embedding.embed_documents(document)

#generating the embedding of the query
query_embedding = embedding.embed_query(query)  

#finding the cosine similarity between the query embedding and document embeddings
similarity_scores = cosine_similarity([query_embedding], document_embeddings)
#both should be 2D list passed in the cosine_similarity function, so we are passing the query embedding as a list and document embeddings as a list of lists

index, score = max(enumerate(similarity_scores[0]), key=lambda x: x[1])# finding the index and similaruty score of the max similar doc
print("Similarity scores:", sorted(list(enumerate(similarity_scores[0])), reverse=True))
print(f"Document with highest similarity: {document[index]}")   