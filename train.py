import argparse
import json
from pathlib import Path
from typing import Dict

import datasets
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, PeftModel


def build_argparser():
    p = argparse.ArgumentParser(description="Fine-tune flan-t5-small with LoRA on recipes data")
    p.add_argument("--base_model", type=str, default="google/flan-t5-small")
    p.add_argument("--data_path", type=str, required=True, help="Path to JSONL dataset with instruction,input,output")
    p.add_argument("--output_dir", type=str, default="models/recipe-lora")
    p.add_argument("--merge_to", type=str, default=None, help="Optional: output dir to save merged full model")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max_source_len", type=int, default=512)
    p.add_argument("--max_target_len", type=int, default=256)
    p.add_argument("--max_samples", type=int, default=None, help="Optional: limit number of samples for quick runs")
    return p


def format_example(ex: Dict[str, str]) -> Dict[str, str]:
    instruction = ex.get("instruction", "Generate a recipe from these ingredients. Return JSON.")
    inp = ex.get("input", "")
    target = ex.get("output", "")
    # For flan-t5, prefix task for better performance
    source = f"Instruction: {instruction}\nIngredients: {inp}\nResponse in JSON with keys: title, ingredients, steps, time, servings.\n"
    return {"src": source, "tgt": target}


def main():
    args = build_argparser().parse_args()

    data_file = Path(args.data_path)
    assert data_file.exists(), f"Dataset not found: {data_file}"

    raw = load_dataset("json", data_files=str(data_file))
    if args.max_samples:
        raw["train"] = raw["train"].select(range(min(args.max_samples, len(raw["train"]))))

    proc = raw["train"].map(format_example, remove_columns=raw["train"].column_names)

    print(f"Loaded {len(proc)} training samples")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    def tok(batch):
        model_inputs = tokenizer(batch["src"], max_length=args.max_source_len, truncation=True)
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(batch["tgt"], max_length=args.max_target_len, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = proc.map(tok, batched=True, remove_columns=proc.column_names)

    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="SEQ_2_SEQ_LM",
        target_modules=["q", "k", "v", "o", "wi", "wo"],
    )
    model = get_peft_model(model, lora_cfg)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    training_args = TrainingArguments(
        output_dir=str(output_dir / "trainer_out"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        fp16=False,
        bf16=False,
        optim="adamw_torch",
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        tokenizer=tokenizer,
        data_collator=collator,
    )

    trainer.train()

    # Save LoRA adapter
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved LoRA adapter to {output_dir}")

    # Optionally merge and save full model (larger but simpler for serving)
    if args.merge_to:
        print("Merging LoRA into base model (this may take a while)...")
        base = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)
        merged = PeftModel(base, output_dir)
        merged = merged.merge_and_unload()
        merge_out = Path(args.merge_to)
        merged.save_pretrained(str(merge_out))
        tokenizer.save_pretrained(str(merge_out))
        print(f"Saved merged model to {merge_out}")


if __name__ == "__main__":
    main()
