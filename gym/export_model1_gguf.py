r"""Merge the Model 1 LoRA into the 4-bit base it was trained on, export a Q8_0 GGUF, and register it with Ollama.

Needs an NVIDIA GPU (bitsandbytes unpacks the 4-bit base there) and its own environment (not ASHAD's .venv). Run from
the folder that holds models/:

    py -3.13 -m venv models\.venv-export
    models\.venv-export\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
    models\.venv-export\Scripts\pip install transformers peft bitsandbytes accelerate safetensors sentencepiece protobuf pyyaml tqdm
    models\.venv-export\Scripts\python -m gym.export_model1_gguf

Writes models/model1/merged_16bit/ and models/model1/model1-q8_0.gguf, then creates the Ollama model ASHAD asks
(ashad/model1.py OLLAMA_MODEL). A step whose output exists is skipped. llama.cpp is fetched at LLAMA_CPP_TAG.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

# The adapter only plans as trained on these exact weights. Merged into the 16-bit unsloth/Qwen3-4B, or quantized
# below 8 bits (q4_k_m), it stops escalating and drops required plan fields, even on rows it was trained on.
BASE_MODEL = "unsloth/Qwen3-4B-unsloth-bnb-4bit"
GGUF_TYPE = "q8_0"
LLAMA_CPP_TAG = "b12973"
LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
OLLAMA_MODEL = "ashad-model1"


def run(*command) -> None:
    print("+", *command, flush=True)
    subprocess.run([str(part) for part in command], check=True)


def merge(base: str, adapter: Path, merged: Path) -> None:
    os.environ["USE_HUB_KERNELS"] = "NO"  # transformers' hub kernels need triton, which has no Windows build
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, device_map={"": 0}).dequantize(dtype=torch.float16)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.save_pretrained(str(merged), safe_serialization=True)
    # The adapter folder holds the tokenizer and chat template the model was trained with.
    AutoTokenizer.from_pretrained(str(adapter)).save_pretrained(str(merged))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=Path("models/model1"), help="Holds lora_adapter/; receives the outputs.")
    parser.add_argument("--llama-cpp", type=Path, default=Path("models/llama.cpp"), help="llama.cpp checkout (fetched when absent).")
    parser.add_argument("--base", default=BASE_MODEL)
    args = parser.parse_args()

    model_dir, llama_cpp = args.model_dir.resolve(), args.llama_cpp.resolve()
    merged, gguf = model_dir / "merged_16bit", model_dir / f"model1-{GGUF_TYPE}.gguf"
    if not gguf.is_file():
        if not (merged / "config.json").is_file():
            merge(args.base, model_dir / "lora_adapter", merged)
        if not (llama_cpp / "convert_hf_to_gguf.py").is_file():
            run("git", "clone", "--depth", "1", "--branch", LLAMA_CPP_TAG, LLAMA_CPP_REPO, llama_cpp)
        run(sys.executable, llama_cpp / "convert_hf_to_gguf.py", merged, "--outfile", gguf, "--outtype", GGUF_TYPE)
    print("GGUF:", gguf, f"({gguf.stat().st_size / 2**30:.2f} GiB)")

    modelfile = model_dir / "Modelfile"
    # ASHAD renders the trained prompt itself (raw mode), so the Modelfile carries no template.
    modelfile.write_text(f"FROM ./{gguf.name}\n", encoding="utf-8")
    if shutil.which("ollama"):
        run("ollama", "create", OLLAMA_MODEL, "-f", modelfile)
    else:
        print(f"Ollama is not installed; install it and run: ollama create {OLLAMA_MODEL} -f {modelfile}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
