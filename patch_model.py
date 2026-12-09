import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch

print("1. Loading the custom patch dataset...")
df = pd.read_csv("data/custom_patch.csv")
patch_dataset = Dataset.from_pandas(df)

print("2. Loading the existing HingBERT model & tokenizer...")
model_path = "models/hingbert_hate_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2)

def tokenize_function(examples):
    return tokenizer(examples["clean_text"], padding="max_length", truncation=True, max_length=128)

tokenized_patch = patch_dataset.map(tokenize_function, batched=True)

# We use CPU since this is only 15 sentences, it will literally take 5 seconds.
print("3. Fine-tuning on the new edge-cases (Active Learning)...")
training_args = TrainingArguments(
    output_dir="./results_patch",
    eval_strategy="no", 
    learning_rate=5e-5, # Slightly higher learning rate to force it to learn these specific words
    per_device_train_batch_size=4,
    num_train_epochs=5, # 5 epochs to ensure it memorizes these new rules
    weight_decay=0.01,
    use_cpu=True,
    logging_steps=5
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_patch,
)

trainer.train()

print("4. Saving the patched model...")
trainer.save_model("models/hingbert_patched")
tokenizer.save_pretrained("models/hingbert_patched")

print("✅ DONE! The model has been successfully patched to catch these edge cases.")
