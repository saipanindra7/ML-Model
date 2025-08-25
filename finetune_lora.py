import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer, SFTConfig
import os
import trl
print(f"TRL version: {trl.__version__}")
print(f"TRL path: {os.path.dirname(trl.__file__)}")

# 1. Configuration
model_name = "mistralai/Mistral-7B-v0.1"
dataset_path = "./pentest_data.jsonl"
output_dir = "./results"
lora_rank = 8
lora_alpha = 16
lora_dropout = 0.05

# 2. Load the dataset
try:
    dataset = load_dataset("json", data_files=dataset_path, split="train")
except Exception as e:
    print(f"Error loading dataset: {e}")
    print("Please ensure 'pentest_data.jsonl' is in the same directory as this script.")
    exit()

# 3. Load Model and Tokenizer with 4-bit Quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    trust_remote_code=True
)
model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# 4. LoRA Configuration
lora_config = LoraConfig(
    r=lora_rank,
    lora_alpha=lora_alpha,
    lora_dropout=lora_dropout,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj"] # Target attention layers for Mistral
)

# Add LoRA adapters to the model
model = get_peft_model(model, lora_config)

# 5. Training Arguments
training_arguments = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    optim="paged_adamw_32bit",
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    save_strategy="epoch",
    logging_steps=1,
    num_train_epochs=3,
    max_steps=-1, # Overwritten by num_train_epochs
    fp16=True,
    push_to_hub=False,
    report_to="none"
)

# 6. Formatting function for the prompt
def formatting_prompts_func(example):
    output_texts = []
    for i in range(len(example['prompt'])):
        text = f"### Instruction: Analyze the following penetration testing tool output and provide a summary of findings and recommended next steps. The output is from the tool: {example['metadata'][i]['tool']}.\n\n### Input:\n{example['prompt'][i]}\n\n### Response:\n{example['response'][i]}"
        output_texts.append(text)
    return output_texts

# 7. Initialize the SFTTrainer
sft_config = SFTConfig(
    dataset_text_field="prompt"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=lora_config,
    formatting_func=formatting_prompts_func,
    tokenizer=tokenizer,
    args=training_arguments,
    max_seq_length=1024,   # <-- move here
    sft_config=sft_config,
)


# 8. Start Fine-Tuning
print("Starting LoRA fine-tuning...")
trainer.train()
print("Fine-tuning completed.")

# 9. Save the fine-tuned model
final_model_path = os.path.join(output_dir, "final_model")
print(f"Saving final model to {final_model_path}")
trainer.save_model(final_model_path)

# # # Example prompt
# # test_prompt = """### Instruction: Analyze the following penetration testing tool output and provide a summary of findings and recommended next steps. The output is from the tool: nmap.

# # ### Input:
# # nmap -sV -p 80,443 192.168.1.50

# # Starting Nmap 7.91
# # Nmap scan report for 192.168.1.50
# # Host is up (0.003s latency).
# # PORT    STATE SERVICE VERSION
# # 80/tcp  open  http    Microsoft IIS httpd 10.0
# # 443/tcp open  ssl/http Microsoft IIS httpd 10.0

# # ### Response:
# # """
