import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)
from trl import SFTConfig, SFTTrainer


model_id = "Qwen/Qwen3-4B-Instruct-2507"
output_dir = "qwen-lora"

set_seed(42)

local_rank = int(os.environ.get("LOCAL_RANK", 0))

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    ),
    device_map={"": local_rank},
    attn_implementation="sdpa",
    use_kernels=False,
    local_files_only=True,
)

model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    local_files_only=True,
)

train_dataset = load_dataset(
    "json",
    data_files="data/Данные_для_кандидатов/train_final.jsonl",
    split="train",
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_dataset,
    peft_config=LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    ),
    args=SFTConfig(
        output_dir=output_dir,
        max_length=512,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        completion_only_loss=True,
        learning_rate=1e-4,
        num_train_epochs=1,
        bf16=False,
        fp16=True,
        gradient_checkpointing=True,
        packing=False,
        logging_steps=25,
        save_strategy="no",
        dataloader_num_workers=2,
        report_to=[],
        seed=42,
        data_seed=42,
    ),
)

trainer.train()
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)