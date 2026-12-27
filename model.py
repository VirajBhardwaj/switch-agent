import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typer import prompt

# the low param model that will act as student
NAME = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16).to("cuda")



tokenizer.padding_side = "left"      # put this right after loading the tokenizer

def ask_many(questions,prompt=""):
    texts = []
    for question in questions:
        messages = []
        if prompt:   
            messages.append({"role": "system", "content": prompt})
        messages.append({"role": "user", "content": question})
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        texts.append(text)
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
    output = model.generate(**inputs, max_new_tokens=500, do_sample=False)             # same generate call as in ask()
    n = inputs["input_ids"].shape[1]
    return tokenizer.batch_decode(output[:, n:], skip_special_tokens=True)



def ask(question):
    messages = [{"role": "user", "content": question}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    output = model.generate(**inputs, max_new_tokens=300, do_sample=False)
    n = inputs["input_ids"].shape[1]
    answer_tokens = output[0][n:]
    reply = tokenizer.decode(answer_tokens, skip_special_tokens=True)
    return reply


if __name__ == "__main__":
    print(ask_many(["What is 2+2?", "Tom has 3 boxes with 4 apples each. He eats 2. How many are left?"]))