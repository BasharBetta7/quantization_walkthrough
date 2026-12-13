"""Small, single-GPU QLoRA example for the science QA JSONL dataset."""

import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3-1.7B-Base"
OUTPUT = ROOT / "outputs" / "science_qlora_adapter"
EPOCHS = 3
ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-4
MAX_LENGTH = 256


def load_examples(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line)["messages"] for line in file if line.strip()]


def encode(messages, tokenizer, device):
    question, answer = (message["content"] for message in messages)
    prompt = f"Question: {question}\nAnswer:"
    # Encode separately so the prompt tokens exactly match inference.
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    answer_ids = tokenizer.encode(" " + answer, add_special_tokens=False)
    ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]
    if len(ids) > MAX_LENGTH:
        raise ValueError(f"Example exceeds {MAX_LENGTH} tokens; increase MAX_LENGTH")
    labels = [-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_token_id]
    return {
        "input_ids": torch.tensor([ids], device=device),
        "attention_mask": torch.ones((1, len(ids)), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], device=device),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU and a compatible bitsandbytes installation.")
    random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define an EOS token")
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=config, device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules="all-linear", bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    train = load_examples(ROOT / "data/science_qa/train.jsonl")
    validation = load_examples(ROOT / "data/science_qa/validation.jsonl")
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=LEARNING_RATE,
    )
    for epoch in range(EPOCHS):
        random.shuffle(train)
        model.train()
        total_loss = 0.0
        for start in range(0, len(train), ACCUMULATION_STEPS):
            group = train[start:start + ACCUMULATION_STEPS]
            optimizer.zero_grad(set_to_none=True)
            for example in group:
                loss = model(**encode(example, tokenizer, device)).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss: {loss.item()}")
                total_loss += loss.item()
                (loss / len(group)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            val_loss = sum(model(**encode(item, tokenizer, device)).loss.item() for item in validation)
        print(f"Epoch {epoch + 1}: train loss={total_loss / len(train):.4f}, "
              f"validation loss={val_loss / len(validation):.4f}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT)
    tokenizer.save_pretrained(OUTPUT)
    print(f"Saved adapter and tokenizer to {OUTPUT}")

    prompt = f"Question: {validation[0][0]['content']}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    model.config.use_cache = True
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=80, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    print("Question:", validation[0][0]["content"])
    print("Generated:", tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
    print("Reference:", validation[0][1]["content"])


if __name__ == "__main__":
    main()
