from google import genai
from datasets import load_dataset
from model import ask_many
from evaluate import get_number

MODEL = "gemini-3.8-flash"
client = genai.Client()       # finds GEMINI_API_KEY by itself


def collect_mistakes(questions, prompt, limit=8):
    mistakes = []
    replies = ask_many(questions["question"], prompt)
    for question, reply, answer in zip(questions["question"], replies, questions["answer"]):
        truth = get_number(answer)
        if get_number(reply) != truth:
            mistakes.append(f"Question: {question}\nReply: {reply}\nCorrect: {truth}")
    return mistakes[:limit]


def write_prompt(history, mistakes):
    request = (
        "You write system prompts for a small 0.6B model solving maths problems.\n"
        f"Prompts tried so far, with scores:\n{history}\n\n"
        "Mistakes made with the current prompt:\n" + "\n\n".join(mistakes) + "\n\n"
        "Based on these, write a new system prompt that will improve the score. "
        "The model must still solve the problem and end with the final number. "
        "Return only the prompt text, with no introduction and no quotes."
    )
    try:
        interaction = client.interactions.create(model=MODEL, input=request)
        return interaction.output_text.strip()
    except Exception as error:
        print("Gemini failed:", error)
        return None


if __name__ == "__main__":
    history = (
        "66.0%: (no prompt)\n"
        "60.0%: You are a helpful and precise assistant for solving math word problems.\n"
        "46.0%: a long prompt with six instructions, including listing every number first\n"
        "12.0%: Underline what the question asks before you start"
    )
    data = load_dataset("openai/gsm8k", "main", split="train")
    practice = data.select(range(200, 216))     # not the 200 dev questions
    mistakes = collect_mistakes(practice, "")
    print(len(mistakes), "mistakes found")
    print(write_prompt(history, mistakes))