import os
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "Handwriting Assignment Generator",
    },
)

def generate_assignment(topic: str) -> str:
    prompt = f"""Write a detailed 3-page assignment on the topic "{topic}".

The assignment should include:
1. A title and introduction
2. Main content divided into sections
3. Key concepts explained in detail
4. Examples where applicable
5. A conclusion

Format the response with clear section headings. Write at least 800 words."""
    
    response = client.chat.completions.create(
        model="google/gemini-3.1-flash-lite",
        messages=[
            {"role": "system", "content": "You are a professor creating detailed academic assignments. Write in clear, well-structured English."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=4096
    )
    
    return response.choices[0].message.content
