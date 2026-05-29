import os
import torch
import logging
import numpy as np
import evaluate
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model, TaskType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_lora_ner(
    base_model: str = "dslim/bert-base-NER",
    dataset_name: str = "lhoestq/conll2003",
    output_dir: str = "./lora_ner_results",
    adapter_dir: str = "./lora_ner_adapter",
    num_train_epochs: int = 3,
    batch_size: int = 8,
):
    logger.info(f"Loading Base Model and Tokenizer: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForTokenClassification.from_pretrained(base_model, num_labels=9, ignore_mismatched_sizes=True)

    # For BERT-based models, the attention projections are named "query" and "value"
    logger.info("Configuring LoRA...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["query", "value"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.TOKEN_CLS
    )

    # Wrap model with LoRA config
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    logger.info(f"Loading dataset: {dataset_name}")
    dataset = load_dataset(dataset_name)

    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True, max_length=128)

        labels = []
        for i, label in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100) # special tokens get label -100
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                else:
                    label_ids.append(-100) # pad / subwords get -100
                previous_word_idx = word_idx
            labels.append(label_ids)

        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    logger.info("Preprocessing and aligning dataset...")
    processed_dataset = dataset.map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=dataset["train"].column_names,
        load_from_cache_file=False
    )

    metric = evaluate.load("seqeval")
    label_list = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=-1)

        true_predictions = [
            [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]

        results = metric.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
            "accuracy": results["overall_accuracy"],
        }

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=max(1, batch_size // 2),
        eval_accumulation_steps=4,
        learning_rate=5e-4,
        num_train_epochs=num_train_epochs,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed_dataset["train"],
        eval_dataset=processed_dataset["validation"],
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info(f"Saving adapter weights and tokenizer to: {adapter_dir}")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    logger.info("LoRA NER model training finished successfully!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune NER model using LoRA")
    parser.add_argument("--base_model", type=str, default="dslim/bert-base-NER", help="Base model name or path")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per GPU")
    parser.add_argument("--output_dir", type=str, default="./lora_ner_results", help="Directory to save training checkpoints")
    parser.add_argument("--adapter_dir", type=str, default="./lora_ner_adapter", help="Directory to save final LoRA adapter weights")
    args = parser.parse_args()

    train_lora_ner(
        base_model=args.base_model,
        num_train_epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        adapter_dir=args.adapter_dir,
    )
