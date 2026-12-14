#LLM has became old, not used now : use chatModels instead of LLMs - dont use it anywhere, not used now a days

from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv() # gemini ke api ke load kiya

# Initialize Gemini model
llm = GoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Send a prompt : string input string op
response = llm.invoke("what is Capital of Uttar Pradesh?") # ques asked to llm using invoke method
# with the help of invoke will send the prompt to the model and get the response

print(response) # print the response from the model