import csv
import json

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from tqdm import tqdm
from data_preprocess import get_system_prompt

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER = "qwen-lora"
VAL_PATH = "data/Данные_для_кандидатов/val.csv"
OUTPUT_PATH = "val_predictions.csv"

BATCH_SIZE = 4
MAX_BATCH_TOKENS = 2048

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    ),
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)

model = PeftModel.from_pretrained(base_model, ADAPTER)
model.eval()
model.config.use_cache = True

if hasattr(model, "activation_checkpointing_disable"):
    model.activation_checkpointing_disable()
else:
    model.gradient_checkpointing_disable()

tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER,
    padding_side="left",
)
tokenizer.padding_side = "left"
tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
tokenizer.truncation_side = "left"

with open(VAL_PATH, encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))


def make_prompt(row):
    messages = json.loads(row["payload"])

    dialogue = "\n".join(
        message["text"]
        for message in messages
        if not message["side"]
    )

    prompt = [
        {
            "role": "system",
            "content": get_system_prompt(row["vertical"])
        },
        {
            "role": "user",
            "content": f"Категория: {row['vertical']}\n\n{dialogue}",
        },
    ]

    return tokenizer.apply_chat_template(
        prompt,
        tokenize=False,
        add_generation_prompt=True,
    )

prepared = []

for row in tqdm(rows, desc="Токенизация"):
    prompt = make_prompt(row)
    length = len(tokenizer(
        prompt,
        add_special_tokens=False,
    )["input_ids"])
    prepared.append((length, row, prompt))

prepared.sort(key=lambda item: item[0])

batches = []
current_batch = []
current_max_length = 0

for item in prepared:
    item_length = item[0]
    new_max_length = max(current_max_length, item_length)

    if current_batch and (
        len(current_batch) >= BATCH_SIZE
        or (len(current_batch) + 1) * new_max_length > MAX_BATCH_TOKENS
    ):
        batches.append(current_batch)
        current_batch = []
        current_max_length = item_length
    else:
        current_max_length = new_max_length

    current_batch.append(item)

if current_batch:
    batches.append(current_batch)

predictions = {}

for batch in tqdm(batches, desc="Inference"):
    prompts = [item[2] for item in batch]

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
        add_special_tokens=False,
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    prompt_width = inputs["input_ids"].shape[1]

    for index, (_, row, _) in enumerate(batch):
        generated_tokens = outputs[index, prompt_width:]
        text = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

        predictions[row["chat_id"]] = text or "NONE"

# Сохраняем в исходном порядке val.csv.
with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["chat_id", "target"])
    writer.writeheader()

    for row in rows:
        writer.writerow({
            "chat_id": row["chat_id"],
            "target": predictions[row["chat_id"]],
        })

scores = []

for vertical in ["Goods", "Transport", "Realty", "Services"]:
    P = T = C = 0

    for row in rows:
        if row["vertical"] != vertical:
            continue

        true = row["target"].strip()
        pred = predictions[row["chat_id"]].strip()

        has_true = true != "NONE"
        has_pred = pred != "NONE"

        P += int(has_pred)
        T += int(has_true)
        C += int(has_pred and has_true and pred == true)

    f1 = 2 * C / (P + T) if P + T else 0.0
    scores.append(f1)

    print(
        f"{vertical}: F1={f1:.6f}, "
        f"C={C}, P={P}, T={T}"
    )

print(f"Macro-F1: {sum(scores) / len(scores):.6f}")
print(f"Предсказания сохранены в {OUTPUT_PATH}")