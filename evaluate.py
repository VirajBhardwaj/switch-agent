import re
import time
from datasets import load_dataset
from model import ask_many, ask


def get_number(text):
    text = text.replace(",", "")                
    numbers = re.findall(r"-?\d+\.?\d*", text)  
    if len(numbers) == 0:
        return None
    return float(numbers[-1])                   


def evaluate(questions, batch_size=16,prompt = ""):
    correct = 0
    start = time.time()
    for i in range(0, len(questions), batch_size):
        end = min(i + batch_size, len(questions))
        batch = questions.select(range(i, end))
        replies = ask_many(batch["question"], prompt)
        for question, reply, answer in zip(batch["question"], replies, batch["answer"]):
            guess = get_number(reply)
            truth = get_number(answer)
            if guess == truth:
                correct += 1
            else:
                print(f"WRONG | Q: {question[:60]}... | guess: {guess} | truth: {truth}")
        print(f"{end} done, {correct} correct")
    score = 100 * correct / len(questions)
    seconds = time.time() - start
    return score, seconds



if __name__ == "__main__":
    PROMPT = "Solve the math problem step by step. Pay close attention to units, conversions, and totals. Keep your calculations brief and end with the final answer."
    data = load_dataset("openai/gsm8k", "main", split="train")
    dev = data.select(range(200))
    score, seconds = evaluate(dev, prompt=PROMPT)
    print(f"Score: {score:.1f}%  Time: {seconds:.0f}s")