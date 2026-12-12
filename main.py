import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

model_id = "Qwen/Qwen3-4B-Instruct-2507"

set_seed(42)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map="auto",
    attn_implementation="sdpa",
)
model.config.use_cache = False
tokenizer = AutoTokenizer.from_pretrained(model_id)
dataset = load_dataset("json", data_files="data/Данные_для_кандидатов/train.jsonl", split="train")
dataset = dataset.shuffle(seed=42).select(range(2000))

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    peft_config=LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    ),
    args=SFTConfig(
        output_dir="qwen-lora",
        max_length=768,
        per_device_train_batch_size=4,
        completion_only_loss=True,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,
        num_train_epochs=1,
        bf16=False,
        fp16=True,
        gradient_checkpointing=True,
        packing=False,
        logging_steps=50,
        save_strategy="no",
        dataloader_num_workers=4,
        seed=42,
        data_seed=42,
    )
)

trainer.train()
trainer.save_model("qwen-lora")
tokenizer.save_pretrained("qwen-lora")