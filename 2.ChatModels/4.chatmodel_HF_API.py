#not working some issue with the provided model side

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-VL-8B-Instruct:parasail",
    task="text-generation",
    #huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of Uttar Pradesh?")

print(result.content)