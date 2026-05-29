import os
import torch
import logging
import numpy as np
import evaluate
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model, TaskType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_lora_sentiment(
    base_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest",
    dataset_name: str = "tweet_eval",
    dataset_config: str = "sentiment",
    output_dir: str = "./lora_sentiment_results",
    adapter_dir: str = "./lora_sentiment_adapter",
    num_train_epochs: int = 3,
    batch_size: int = 16,
):
    logger.info(f"Loading Base Model and Tokenizer: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=3, ignore_mismatched_sizes=True)

    # Configure LoRA Parameters for Sequence Classification
    logger.info("Configuring LoRA...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["query", "value"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_CLS
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    logger.info(f"Loading dataset: {dataset_name} ({dataset_config})")
    dataset = load_dataset(dataset_name, dataset_config)

    def preprocess_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=128)

    logger.info("Preprocessing dataset...")
    processed_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        load_from_cache_file=False
    )

    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy.compute(predictions=predictions, references=labels)["accuracy"],
            "f1_weighted": f1.compute(
                predictions=predictions, references=labels, average="weighted"
            )["f1"],
        }

    # Define training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=max(1, batch_size // 2),
        eval_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=num_train_epochs,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed_dataset["train"],
        eval_dataset=processed_dataset["validation"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    # Train
    logger.info("Starting training...")
    trainer.train()

    logger.info(f"Saving adapter weights and tokenizer to: {adapter_dir}")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    logger.info("LoRA sentiment classifier training finished successfully!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune Sentiment Classifier using LoRA")
    parser.add_argument("--base_model", type=str, default="cardiffnlp/twitter-roberta-base-sentiment-latest", help="Base model name or path")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size per GPU")
    parser.add_argument("--output_dir", type=str, default="./lora_sentiment_results", help="Directory to save training checkpoints")
    parser.add_argument("--adapter_dir", type=str, default="./lora_sentiment_adapter", help="Directory to save final LoRA adapter weights")
    args = parser.parse_args()

    train_lora_sentiment(
        base_model=args.base_model,
        num_train_epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        adapter_dir=args.adapter_dir,
    )
