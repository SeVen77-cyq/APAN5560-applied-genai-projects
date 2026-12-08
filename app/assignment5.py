"""Serve the GPT-2 checkpoint post-trained for Assignment 5."""

import os
import re
from functools import cache
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, StringConstraints
from typing import Annotated

router = APIRouter()
DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[1] / "models" / "assignment5_gpt2_rl"
)
FORMAT_INSTRUCTION = (
    "Write the answer in this format: start with Answer: and put End. "
    "on its own final line.\n\n"
    "Human: What color is a ripe banana?\n"
    "Assistant: Answer: A ripe banana is yellow.\n"
    "End.\n\n"
)
FORMAT_PATTERN = re.compile(r"Answer:[ \t]*(.*?)\nEnd\.", re.DOTALL)


class Assignment5Request(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


def passes_format(text: str) -> bool:
    match = FORMAT_PATTERN.fullmatch(text.strip())
    return match is not None and bool(match.group(1).strip())


@cache
def load_checkpoint(checkpoint: Path):
    required_files = ("config.json", "model.safetensors", "tokenizer.json")
    if any(not (checkpoint / name).is_file() for name in required_files):
        raise HTTPException(503, "Assignment 5 checkpoint is missing or incomplete. See ASSIGNMENT5.md.")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True)
    return tokenizer, model.eval()


@router.post("/generate_with_rl")
def generate_with_rl(request: Assignment5Request):
    import torch

    checkpoint = Path(os.environ.get("ASSIGNMENT5_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
    tokenizer, model = load_checkpoint(checkpoint)
    prompt = f"{FORMAT_INSTRUCTION}Human: {request.question}\n\nAssistant:"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)[-256:]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)

    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_ids = output[0, input_ids.shape[1]:].tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return {"generated_text": text, "format_pass": passes_format(text)}
