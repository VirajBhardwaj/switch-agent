from datasets import load_dataset
from model import ask_many
from evaluate import evaluate, get_number
import time


def collect_correct(questions, prompt=""):
    examples = []
    batch_size = 16
    for i in range(0, len(questions), batch_size):
        end = min((i + batch_size), len(questions))
        batch = questions.select(range(i, end))
        replies = ask_many(batch["question"], prompt)
        for question, reply, answer in zip(batch["question"], replies, batch["answer"]):
            guess = get_number(reply)
            truth = get_number(answer)
            if guess == truth:
                examples.append({"question": question, "reply": reply})
    return examples


if __name__ == "__main__":
    data = load_dataset("openai/gsm8k", "main", split="train")
    practice = data.select(range(200, 264))     # 64 questions, none from the dev set
    examples = collect_correct(practice)
    print(len(examples), "correct out of", len(practice))
    print(examples[0])