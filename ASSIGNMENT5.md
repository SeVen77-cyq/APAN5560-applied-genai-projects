# Assignment 5 model inference

The endpoint uses the locally saved GPT-2 checkpoint post-trained with REINFORCE.
Place the extracted checkpoint in `models/assignment5_gpt2_rl/` before running
the container. The directory must contain `model.safetensors`, `config.json`,
and the tokenizer files from the training notebook.

From the repository root, run:

```bash
docker build --platform linux/amd64 -t applied-genai-a5 .
docker run --rm --platform linux/amd64 -p 8000:8000 \
  --mount "type=bind,src=$PWD/models/assignment5_gpt2_rl,dst=/code/models/assignment5_gpt2_rl,readonly" \
  applied-genai-a5
```

From a second terminal, send a question:

```bash
curl --fail-with-body -sS http://localhost:8000/generate_with_rl \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the capital of France?"}'
```

The response contains `generated_text` and a `format_pass` boolean. A passing
response starts with `Answer:`, contains a body, and ends with `End.` on its
own line. The endpoint returns the model's completion directly. The format
check measures formatting only.

Use `ASSIGNMENT5_CHECKPOINT` to set an alternative checkpoint path. When using
Docker, this path must be visible inside the container.
