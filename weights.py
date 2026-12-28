from datasets import load_dataset
from evaluate import evaluate, get_number
import time
from model import model, ask_many
from peft import LoraConfig, get_peft_model


def add_lora():
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)            # which model, and which settings?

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
    question = ["Tom has 3 boxes with 4 apples each. He eats 2. How many are left?"]
    before = ask_many(question)
    lora_model = add_lora()
    lora_model.print_trainable_parameters()
    after = ask_many(question)
    print("Same reply?", before == after)