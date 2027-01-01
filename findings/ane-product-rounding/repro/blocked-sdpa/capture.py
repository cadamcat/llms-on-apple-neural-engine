"""Save the queries, keys and values that one attention layer of a Hugging Face model sees.

    python capture.py Qwen/Qwen3-0.6B --tokens tokens.json --length 16384 --layer 1 --output layer1-16384.npz
    python capture.py Qwen/Qwen3-0.6B --text book.txt      --length 16384 --layer 1 --output layer1-16384.npz

Needs torch, transformers and NumPy. Only the layers up to the chosen one are loaded and run, in FP32 on the CPU.
The arrays are FP16, after the query and key norms and the rotary embedding: q [heads, rows, dim] for the last
positions, k and v [key/value heads, length, dim]. Works for models that use transformers' attention interface.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", help="model name or local folder")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", type=Path, help="JSON list of token IDs")
    source.add_argument("--text", type=Path, help="UTF-8 text file")
    parser.add_argument("--length", type=int, default=16384, help="number of tokens to read")
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--rows", type=int, default=64, help="number of final positions to keep queries for")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.tokens:
        tokens = json.loads(args.tokens.read_text())
    else:
        tokens = AutoTokenizer.from_pretrained(args.model)(args.text.read_text("utf-8"), add_special_tokens=False).input_ids
    if len(tokens) < args.length:
        raise SystemExit(f"the input has only {len(tokens)} tokens")

    config = AutoConfig.from_pretrained(args.model)
    text_config = config.get_text_config()
    text_config.num_hidden_layers = args.layer + 1
    if getattr(text_config, "layer_types", None):
        text_config.layer_types = text_config.layer_types[: args.layer + 1]
    model = AutoModelForCausalLM.from_pretrained(args.model, config=config, dtype=torch.float32, attn_implementation="sdpa").eval()

    captured, attention = {}, ALL_ATTENTION_FUNCTIONS["sdpa"]

    def capture(module, query, key, value, *rest, **options):
        if module.layer_idx == args.layer:
            captured.update(q=query[0, :, -args.rows :], k=key[0], v=value[0])
        return attention(module, query, key, value, *rest, **options)

    ALL_ATTENTION_FUNCTIONS["sdpa"] = capture
    with torch.no_grad():
        model(torch.tensor([tokens[: args.length]]), use_cache=False, logits_to_keep=1)
    arrays = {name: x.numpy().astype(np.float16) for name, x in captured.items()}
    np.savez(args.output, **arrays)
    print({name: x.shape for name, x in arrays.items()}, "largest |v|", float(np.abs(arrays["v"]).max()))


main()
