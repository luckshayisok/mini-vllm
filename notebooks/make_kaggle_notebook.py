"""Writes notebooks/kaggle_reproduce.ipynb: upload the repo as a Kaggle dataset (or git clone),
pick a T4 GPU, Run All. Kept as a generator so the notebook never drifts from the scripts."""
import json
import os

cells = [
    ("markdown", "# mini-vLLM: reproduce everything on a Kaggle T4\n"
                 "Settings -> Accelerator -> GPU T4 x1, Internet on. Then Run All."),
    ("code", "!git clone https://github.com/luckshayisok/mini-vllm.git 2>/dev/null || true\n"
             "%cd mini-vllm\n"
             "!pip -q install fastapi 'uvicorn[standard]' httpx openai safetensors"),
    ("code", "!python -c \"from huggingface_hub import snapshot_download as d; "
             "d('Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/Qwen2.5-0.5B-Instruct')\""),
    ("code", "!python -m pytest tests -q\n"
             "!python scripts/check_correctness.py --dtype float32\n"
             "!python scripts/check_correctness.py --dtype float16"),
    ("code", "!python scripts/phase_experiments.py all"),
    ("code", "!PY=python bash bench/run_all.sh"),
    ("code", "from IPython.display import Image, Markdown, display\n"
             "for f in ['throughput', 'phase3_static_batching', 'phase4_kv_memory', 'phase5_continuous_batching']:\n"
             "    display(Image(f'results/{f}.png'))\n"
             "display(Markdown(open('results/latency_table.md').read()))"),
]
nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU"},
    "cells": [
        {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
         **({"outputs": [], "execution_count": None} if t == "code" else {})}
        for t, s in cells
    ],
}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_reproduce.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
