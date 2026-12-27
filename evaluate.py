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


def evaluate(questions, batch_size=16):
    correct = 0
    start = time.time()
    for i in range(0, len(questions), batch_size):
        end = min(i + batch_size, len(questions))
        batch = questions.select(range(i, end))
        replies = ...                        # ask all of batch["question"] at once
        for reply, answer in zip(replies, batch["answer"]):
            guess = get_number(reply)
            truth = ...                      # same idea as before
            if ...:                          # when is it correct?
                correct += 1
        print(f"{end} done, {correct} correct")
    score = 100 * correct / len(questions)
    seconds = time.time() - start
    return score, seconds

if __name__ == "__main__":
    data = load_dataset("openai/gsm8k", "main", split="train")
    dev = data.select(range(20))
    score, seconds = evaluate(dev)
    print(f"Score: {score:.1f}%  Time: {seconds:.0f}s")