import openai
from dotenv import load_dotenv

load_dotenv()

openai.api_key = os.getenv("OPENROUTER_API_KEY")

model = "openai/gpt-4o-mini"

prompt = "you are a persuadee in a persuasion dialogue. The persuadeer is trying to convince you to donate to a charity. This is your persona: {persona}. This is the dialogue so far: {dialogue}. Please respond to the persuadeer's last message."

response = openai.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": prompt},
    ],
)

print(response.choices[0].message.content)