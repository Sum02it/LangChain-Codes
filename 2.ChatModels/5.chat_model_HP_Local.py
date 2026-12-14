
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline #here we are using the local model from huggingface using the pipeline method

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(
        temperature=0.7,
        max_new_tokens=256
    )
)
# not downloaded themode, if u want to run it download it, just by running the code and it will download and then give the output

#downloaded the model from huggingface and using it locally without any API key or internet connection but its of 2gb u can delete it later

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of Uttar Pradesh?")
print(result.content)
