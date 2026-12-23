import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("TCS_API_KEY")
base_url = os.getenv("TCS_BASE_URL")
model = os.getenv("TCS_MODEL")

if not api_key:
    raise ValueError("TCS_API_KEY is missing from .env")

if not base_url or not model:
    raise ValueError("TCS_BASE_URL or TCS_MODEL is missing")

client = OpenAI(
    api_key=api_key,
    base_url=base_url
)

try:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are an insurance rating assistant."
            },
            {
                "role": "user",
                "content": "Explain what insurance premium means in two sentences."
            }
        ],
        temperature=0.2,
        max_tokens=150
    )

    print("\nAPI CONNECTION SUCCESSFUL")
    print(response.choices[0].message.content)

except Exception as e:
    print("\nAPI CONNECTION FAILED")
    print(type(e).__name__, str(e))