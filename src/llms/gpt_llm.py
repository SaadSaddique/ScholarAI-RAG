import os
from dotenv import load_dotenv
import openai

# Load the .env file
load_dotenv()

class OpenAILLM:
    def __init__(self, model_name="gpt-3.5-turbo"):
        self.model_name = model_name
        # Get the API key from the environment variable
        openai.api_key = os.getenv("OPENAI_API_KEY")
        if not openai.api_key:
            raise ValueError("OpenAI API key not found. Make sure it is set in the .env file.")

    def generate(self, prompt):
        response = openai.ChatCompletion.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        return response.choices[0].message["content"]
