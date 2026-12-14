"""Derive one shared static cache shape using only frozen input token lengths."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    config = json.loads(args.manifest.read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    counts = {}
    for split in ("train", "eval"):
        counts[split] = [
            len(tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False,
            ))
            for row in config[split]
        ]
    largest = max(max(row) for row in counts.values())
    required = largest + config["cap"] - 1
    capacity = max(384, ((required+127)//128)*128)
    model_context = json.loads((args.model / "config.json").read_text())["max_position_embeddings"]
    if largest + config["cap"] > model_context or capacity > model_context:
        parser.error("frozen prompts exceed the model context")
    print(json.dumps({"prefix_lengths": counts, "max_prefix": largest, "new_token_cap": config["cap"],
                      "minimum_cache_capacity": required, "paired_cache_capacity": capacity,
                      "model_context": model_context}, indent=2))


if __name__ == "__main__":
    main()
