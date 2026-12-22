def chat_ids(tokenizer, messages) -> list[int]:
    """apply_chat_template -> plain list[int], across transformers versions."""
    out = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if hasattr(out, "keys") and "input_ids" in out:
        out = out["input_ids"]
    if hasattr(out, "ids"):  # tokenizers.Encoding
        out = out.ids
    if hasattr(out, "tolist"):
        out = out.tolist()
    if out and isinstance(out[0], list):
        out = out[0]
    if out and hasattr(out[0], "ids"):
        out = out[0].ids
    return [int(x) for x in out]
