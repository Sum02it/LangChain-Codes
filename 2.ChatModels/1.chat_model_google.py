from langchain_google_genai import ChatGoogleGenerativeAI 
#here we are using chat model instead of llm model, so we have to import chat model from langchain_google_genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv() # gemini ke api ke load kiya

chat_model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite" ,
    temperature=1.7,  # Adjust the temperature for response randomness
    #lower temperature means more deterministic responses, while higher temperature means more random responses
    #heigher temperature means more creative responses, while lower temperature means more focused responses
    max_output_tokens=256  # Adjust the maximum output tokens for response length (to save money we can reduce the max_output_tokens, but if we want more detailed response then we can increase the max_output_tokens)
)

response = chat_model.invoke("suggest 5 indian male names") # ques asked to llm using invoke method
# with the help of invoke will send the prompt to the model and get the response

print(response.text) # print the response from the model : use text
# we would get multiple things in the response like text, metadata, etc. but we are interested in the text part of the response so we will print only the text part of the response
# if we want to get the text part of the response we can use response.text
# or if we want the answer then use the content attribute of the response object, which will give us the answer in a more structured way.