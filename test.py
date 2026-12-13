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
from postprocess import fuzzy_snap

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER = "qwen-lora"
TEST_PATH = "data/Данные_для_кандидатов/test.csv"
OUTPUT_PATH = "answer.csv"

BATCH_SIZE = 4
MAX_BATCH_TOKENS = 2048
MAX_PROMPT_TOKENS = 1024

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
    use_kernels=False,
    local_files_only=True,
)

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER,
    local_files_only=True,
)
model.eval()
model.config.use_cache = True

if hasattr(model, "activation_checkpointing_disable"):
    model.activation_checkpointing_disable()
else:
    model.gradient_checkpointing_disable()

tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER,
    padding_side="left",
    local_files_only=True,
)
tokenizer.padding_side = "left"
tokenizer.truncation_side = "left"
tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

with open(TEST_PATH, encoding="utf-8", newline="") as f:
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
            "content": get_system_prompt(row["vertical"]),
        },
        {
            "role": "user",
            "content": (
                f"Категория: {row['vertical']}\n\n"
                f"{dialogue}"
            ),
        },
    ]

    rendered = tokenizer.apply_chat_template(
        prompt,
        tokenize=False,
        add_generation_prompt=True,
    )

    return rendered, dialogue

prepared = []

for row in tqdm(rows, desc="Токенизация"):
    prompt, dialogue = make_prompt(row)

    length = min(
        len(tokenizer(
            prompt,
            add_special_tokens=False,
        )["input_ids"]),
        MAX_PROMPT_TOKENS,
    )

    prepared.append((
        length,
        row,
        prompt,
        dialogue,
    ))

prepared.sort(key=lambda item: item[0])

batches = []
current_batch = []
current_max_length = 0

for item in prepared:
    new_max_length = max(current_max_length, item[0])

    if current_batch and (
        len(current_batch) >= BATCH_SIZE
        or (len(current_batch) + 1) * new_max_length > MAX_BATCH_TOKENS
    ):
        batches.append(current_batch)
        current_batch = []
        current_max_length = item[0]
    else:
        current_max_length = new_max_length

    current_batch.append(item)

if current_batch:
    batches.append(current_batch)

predictions = {}
snapped_changes = 0

for batch in tqdm(batches, desc="Inference"):
    prompts = [item[2] for item in batch]

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_PROMPT_TOKENS,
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

    for index, (_, row, _, dialogue) in enumerate(batch):
        raw_text = tokenizer.decode(
            outputs[index, prompt_width:],
            skip_special_tokens=True,
        ).strip()

        if not raw_text or raw_text.upper() == "NONE":
            raw_text = "NONE"

        final_text = fuzzy_snap(
            raw_text,
            dialogue,
        )

        snapped_changes += int(final_text != raw_text)

        predictions[str(row["chat_id"])] = final_text

with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["chat_id", "target_price"],
        lineterminator="\n",
    )
    writer.writeheader()

    for row in rows:
        writer.writerow({
            "chat_id": str(row["chat_id"]),
            "target_price": predictions[str(row["chat_id"])],
        })

with open(OUTPUT_PATH, encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    answer_rows = list(reader)

    assert reader.fieldnames == ["chat_id", "target_price"]

expected_ids = [str(row["chat_id"]) for row in rows]
answer_ids = [row["chat_id"] for row in answer_rows]

assert len(answer_rows) == len(rows), "Неверное число строк"
assert len(set(answer_ids)) == len(answer_ids), (
    "Есть повторяющиеся chat_id"
)
assert set(answer_ids) == set(expected_ids), (
    "Набор chat_id не совпадает"
)
assert all(
    row["target_price"].strip()
    for row in answer_rows
), "Есть пустые target_price"
