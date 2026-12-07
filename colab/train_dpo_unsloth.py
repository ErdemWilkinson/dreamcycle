"""Google Colab (Free T4 GPU) Unsloth DPO Training Script for DreamCycle.

Usage on Google Colab (T4, 15GB VRAM):
  1. Upload your `candidate_gen_XXXX_dpo.jsonl` file from `dreamcycle/data/evolution/`.
  2. Install Unsloth:
       !pip install -q "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
       !pip install -q --no-deps trl peft accelerate bitsandbytes datasets
  3. Run this script:
       !python train_dpo_unsloth.py --dataset candidate_gen_0002_dpo.jsonl --output lora_v2
  4. Export to GGUF or Ollama and evaluate with `dreamcycle benchmark` before replacing v1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_dpo_records(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if all(k in row for k in ("prompt", "chosen", "rejected")):
            records.append(
                {
                    "prompt": str(row["prompt"]),
                    "chosen": str(row["chosen"]),
                    "rejected": str(row["rejected"]),
                }
            )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Train DreamCycle v2 LoRA via Unsloth DPO on T4")
    parser.add_argument("--base-model", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("dreamcycle_lora_v2"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-6)
    args = parser.parse_args()

    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    from unsloth import FastLanguageModel, PatchDPOTrainer

    PatchDPOTrainer()

    rows = load_dpo_records(args.dataset)
    if not rows:
        raise ValueError(f"No valid (prompt, chosen, rejected) rows found in {args.dataset}")
    print(f"[COLAB-DPO] Loaded {len(rows)} verified DPO preference pairs from {args.dataset}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    def format_with_chat_template(row: dict[str, str]) -> dict[str, str]:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return {
            "prompt": prompt_text,
            "chosen": row["chosen"] + (tokenizer.eos_token or ""),
            "rejected": row["rejected"] + (tokenizer.eos_token or ""),
        }

    train_ds = Dataset.from_list([format_with_chat_template(r) for r in rows])
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        processing_class=tokenizer,
        train_dataset=train_ds,
        args=DPOConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_ratio=0.1,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            beta=0.1,
            fp16=True,
            logging_steps=1,
            optim="adamw_8bit",
            output_dir=str(args.output),
            report_to="none",
        ),
    )
    trainer.train()
    model.save_pretrained(str(args.output))
    tokenizer.save_pretrained(str(args.output))
    print(f"[COLAB-DPO] Saved v2 LoRA adapter to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
