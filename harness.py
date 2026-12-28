from google import genai
from datasets import load_dataset
from model import ask_many
from evaluate import evaluate, get_number
import time 
from dotenv import load_dotenv
load_dotenv()          # reads the key from .env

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


def harness_update(prompt, score, history, practice, dev):
    start = time.time()
    mistakes = collect_mistakes(practice, prompt)
    new_prompt = write_prompt(history, mistakes)
    if new_prompt is None:                 # Gemini failed, so nothing changes
        return prompt, score, history, time.time() - start

    new_score, test_seconds = evaluate(dev, prompt=new_prompt)
    history += f"\n{new_score:.1f}% in {test_seconds:.0f}s: {new_prompt} "
    seconds = time.time() - start

    if new_score > score:                                # when do we KEEP the new prompt?
        return new_prompt, new_score, history, seconds
    return prompt, score, history, seconds      # undo: what do we go back to?




if __name__ == "__main__":
    history = """66.0% in 165s: (no prompt)
                60.0% in 141s: You are a helpful and precise assistant for solving math word problems.
                60.5% in 119s: Solve the math problem step by step. Pay close attention to units, conversions, and totals. Keep your calculations brief and end with the final answer.
                12.0% in 46s: Underline what the question asks before you start"""  
    data = load_dataset("openai/gsm8k", "main", split="train")
    dev = data.select(range(200))
    practice = data.select(range(200, 216))
    prompt, score, history, seconds = harness_update("", 66.0, history, practice, dev)
    print("Kept prompt:", repr(prompt), "| score:", score, "| seconds:", round(seconds))