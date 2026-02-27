import os
import glob
from PyPDF2 import PdfReader

def extract_text_from_pdfs(pdf_folder):
    all_text = ""
    for filepath in glob.glob(os.path.join(pdf_folder, "*.pdf")):
        reader = PdfReader(filepath)
        for page in reader.pages:
            text = page.extract_text()
            if text:
                all_text += text + "\n"
    return all_text

pdf_text = extract_text_from_pdfs("path_to_your_pdf_folder")


def chunk_text(text, max_length=1024):
    import textwrap
    return textwrap.wrap(text, max_length)

chunks = chunk_text(pdf_text)


from datasets import Dataset

dataset = Dataset.from_dict({"text": chunks})
dataset = dataset.train_test_split(test_size=0.05)

from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "./models/deepseek-coder-1.3b-base" 

tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)


def tokenize_function(example):
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=512)

tokenized_datasets = dataset.map(tokenize_function, batched=True)


from transformers import DataCollatorForLanguageModeling

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)


from transformers import TrainingArguments, Trainer

training_args = TrainingArguments(
    output_dir="./results",
    overwrite_output_dir=True,
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=3,
    weight_decay=0.01,
    save_strategy="epoch",
    fp16=True,
    logging_steps=10,
    save_total_limit=2,
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)


trainer.train()