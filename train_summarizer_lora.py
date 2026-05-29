import os
import torch
import logging
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model, TaskType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_lora_summarizer(
    base_model: str = "facebook/bart-large-cnn",
    dataset_name: str = "knkarthick/samsum",
    output_dir: str = "./lora_summarizer_results",
    adapter_dir: str = "./lora_summarizer_adapter",
    num_train_epochs: int = 3,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
):
    logger.info(f"Loading Base Model and Tokenizer: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model)

    logger.info("Configuring LoRA...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM
    )

    # Wrap model with LoRA config
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    logger.info(f"Loading dataset: {dataset_name}")
    dataset = load_dataset(dataset_name)

    def preprocess_function(examples):
        inputs = ["summarize: " + doc for doc in examples["dialogue"]]
        model_inputs = tokenizer(inputs, max_length=1024, truncation=True)

        labels = tokenizer(examples["summary"], max_length=256, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    logger.info("Preprocessing dataset...")
    processed_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        load_from_cache_file=False
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=max(1, batch_size // 2),
        eval_accumulation_steps=4,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=3e-4,
        num_train_epochs=num_train_epochs,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        remove_unused_columns=False,
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed_dataset["train"],
        eval_dataset=processed_dataset["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info(f"Saving adapter weights and tokenizer to: {adapter_dir}")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    logger.info("LoRA summarizer training finished successfully!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune BART Summarizer using LoRA")
    parser.add_argument("--base_model", type=str, default="facebook/bart-large-cnn", help="Base model name or path")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size per GPU")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--output_dir", type=str, default="./lora_summarizer_results", help="Directory to save training checkpoints")
    parser.add_argument("--adapter_dir", type=str, default="./lora_summarizer_adapter", help="Directory to save final LoRA adapter weights")
    args = parser.parse_args()

    train_lora_summarizer(
        base_model=args.base_model,
        num_train_epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        output_dir=args.output_dir,
        adapter_dir=args.adapter_dir,
    )
