import re
import time
from datasets import load_dataset
from model import ask


def get_number(text):
    text = text.replace(",", "")                
    numbers = re.findall(r"-?\d+\.?\d*", text)  
    if len(numbers) == 0:
        return None
    return float(numbers[-1])                   


def evaluate(questions):
    correct = 0
    start = time.time()
    for q in questions:
        reply = ask(q["question"])
        guess = get_number(reply)
        truth = get_number(q["answer"])
        if guess == truth:
            correct += 1
        else:
            print("WRONG | guess:", guess, "| truth:", truth)
            print("...", reply[-200:])
            print("-" * 40)
    score = 100 * correct / len(questions)
    seconds = time.time() - start
    return score, seconds


if __name__ == "__main__":
    data = load_dataset("openai/gsm8k", "main", split="train")
    dev = data.select(range(20))
    score, seconds = evaluate(dev)
    print(f"Score: {score:.1f}%  Time: {seconds:.0f}s")