# switch-agent

A small experiment in self-improving AI. The goal is a controller that learns whether to update a model's **harness** (its prompt) or its **weights** (LoRA training), based on which one gives more **score gain per minute**.

**Status:** work in progress. The evaluation works, and the harness update is written but not fully tested. Weight updates and the controller come next.

## The question

With a fixed time budget, can a controller learn which update to make next, without trying both every time?

## Setup

- **Model:** Qwen3-0.6B with thinking turned off, running locally on an RTX 5060 Laptop GPU
- **Task:** GSM8K maths word problems
- **Dev set:** the first 200 training questions, used to score each prompt
- **Practice set:** the next 16 training questions, used to find mistakes
- **Test set:** the GSM8K test split, not used until the final results
- **Harness writer:** Gemini API (`gemini-3.8-flash`)

An answer is correct if the last number in the model's reply matches the last number in the GSM8K solution.

## Results so far

| Prompt | Score | Time |
|---|---|---|
| No prompt | **66.0%** | 165 s |
| Written by Gemini | 60.5% | 119 s |
| "Helpful and precise assistant..." | 60.0% | 141 s |
| Long structured prompt | 46.0% | 116 s |
| "Underline what the question asks..." | 12.0% | 46 s |

Each prompt was run once on the same 200 questions. No prompt has beaten the baseline yet.

## How the harness update works

1. The model answers the practice questions with the current prompt.
2. Up to 8 of its mistakes go to Gemini, along with the prompts tried so far and their scores.
3. Gemini writes a new prompt, which is scored on the dev set.
4. The new prompt is kept only if it scores higher. Otherwise the old one stays.

If the Gemini call fails, nothing changes.

## Files

- `model.py`: loads the model and answers questions in batches
- `evaluate.py`: marks the answers and returns the score and time
- `harness.py`: runs one harness update, then keeps or undoes it

## Install

You need an NVIDIA GPU, because the model is loaded onto `cuda`. The project is developed on Linux with Python 3.12.

```bash
git clone https://github.com/VirajBhardwaj/switch-agent.git
cd switch-agent
python3.12 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers datasets google-genai
```

The model and dataset download from Hugging Face on the first run.

## Run it

Score a prompt on the dev set. No API key is needed:

```bash
python evaluate.py
```

This scores the text in `PROMPT` at the bottom of `evaluate.py`. Set it to `""` to measure the no-prompt baseline.

Run one harness update. This needs a Gemini API key in your shell, because the code does not read a `.env` file:

```bash
export GEMINI_API_KEY="your-key"
python harness.py
```

## Next steps

- [x] Batched evaluation and first baseline
- [ ] Test the harness update and undo
- [ ] Weight updates: LoRA on the model's own correct answers
- [ ] Controller that chooses by gain per minute
- [ ] Compare with harness only, weights only, alternating and try-both, with equal time and 3 seeds
