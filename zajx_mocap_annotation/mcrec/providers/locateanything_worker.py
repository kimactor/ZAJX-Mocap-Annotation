# -*- coding: utf-8 -*-
"""External LocateAnything-3B worker (run with an environment containing torch/transformers).

Request:  {"id": "...", "image_path": "...", "categories": ["person", "box"]}
Response: {"id": "...", "ok": true, "result": {"image_size": [w,h], "raw_response": "...", "boxes": [{"label","bbox"}]}}
"""
from __future__ import annotations

import argparse
import os
import time

import torch
from PIL import Image

from locate_parsing import normalize_categories, parse_answer
from worker_common import run_jsonl_worker

PROVIDER = "locateanything"
DEFAULT_GENERATION_MODE = "hybrid"
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.1


def _load_runtime(args) -> dict:
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    model_path = os.path.abspath(args.model)
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"LocateAnything model directory not found: {model_path}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for LocateAnything3B")

    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(args.device).eval()
    load_seconds = round(time.time() - started, 2)
    return {
        "tokenizer": tokenizer,
        "processor": processor,
        "model": model,
        "device": args.device,
        "generation_mode": args.generation_mode,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "info": {
            "model_path": model_path,
            "device": args.device,
            "load_seconds": load_seconds,
            "generation_mode": args.generation_mode,
        },
    }


def _predict(runtime: dict, request: dict) -> dict:
    image_path = request.get("image_path")
    if not image_path or not os.path.isfile(image_path):
        raise FileNotFoundError(f"image not found: {image_path}")
    raw_categories = request.get("categories")
    if raw_categories is None:
        raw_categories = request.get("query")
    categories = normalize_categories(raw_categories)
    if not categories:
        raise ValueError("no categories provided for LocateAnything3B")
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    prompt = "Locate all the instances that matches the following description: " + "</c>".join(categories) + "."

    processor = runtime["processor"]
    tokenizer = runtime["tokenizer"]
    model = runtime["model"]
    device = runtime["device"]
    max_new_tokens = int(request.get("max_new_tokens") or runtime["max_new_tokens"])
    temperature = float(runtime["temperature"])
    generation_mode = str(request.get("generation_mode") or runtime["generation_mode"])

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = processor.process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos, return_tensors="pt").to(device)
    pixel_values = inputs["pixel_values"].to(torch.bfloat16)
    with torch.inference_mode():
        response = model.generate(
            pixel_values=pixel_values,
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_grid_hws=inputs.get("image_grid_hws", None),
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            generation_mode=generation_mode,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            verbose=False,
        )
    answer = response[0] if isinstance(response, tuple) else response
    if isinstance(answer, list):
        answer = answer[0] if answer else ""
    answer = str(answer)
    return {
        "image_size": [width, height],
        "prompt": prompt,
        "raw_response": answer,
        "boxes": parse_answer(answer, width, height),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--generation-mode", default=DEFAULT_GENERATION_MODE)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    args = parser.parse_args()
    return run_jsonl_worker(PROVIDER, lambda: _load_runtime(args), _predict)


if __name__ == "__main__":
    raise SystemExit(main())
