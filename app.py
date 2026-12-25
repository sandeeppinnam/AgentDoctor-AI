"""Standalone AgentDoctor research demo (no tool execution)."""
from __future__ import annotations

import os
import threading
import time

# ZeroGPU must be enabled explicitly in the Space variables. Import its
# integration before loading torch or placing the model on CUDA.
ZERO_GPU = os.getenv("AGENTDOCTOR_ZERO_GPU", "0") == "1"
if ZERO_GPU:
    import spaces

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from agentdoctor import (
    EXAMPLES, build_prompt, recover_json, review_diagnosis, summarize_review,
)

BASE_MODEL = os.getenv("AGENTDOCTOR_BASE", "Qwen/Qwen3-4B-Base")
ADAPTER_MODEL = os.getenv(
    "AGENTDOCTOR_ADAPTER", "Sandpinn06/adaption_ai_agent_failure_diagnosis"
)
MAX_NEW_TOKENS = 300
MAX_INPUT_TOKENS = 3000
MAX_INPUT_CHARS = 12000
MODEL = TOKENIZER = None
LOAD_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()


def load_model():
    global MODEL, TOKENIZER
    with LOAD_LOCK:
        if MODEL is not None and TOKENIZER is not None:
            return MODEL, TOKENIZER
        token = os.getenv("HF_TOKEN")
        auth = {"token": token} if token else {}
        device = os.getenv("AGENTDOCTOR_DEVICE", "auto").lower()
        if device not in {"auto", "cuda", "cpu"}:
            raise ValueError("AGENTDOCTOR_DEVICE must be auto, cpu, or cuda")
        if ZERO_GPU:
            device = "cuda"
        elif device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not ZERO_GPU and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        # FP16 preserves the notebook's inference configuration. CPU FP32 is
        # available as an opt-in on machines with adequate RAM for the 4B model.
        dtype_name = os.getenv("AGENTDOCTOR_DTYPE", "float16")
        dtypes = {"float16": torch.float16, "float32": torch.float32,
                  "bfloat16": torch.bfloat16}
        if dtype_name not in dtypes:
            raise ValueError("Unsupported AGENTDOCTOR_DTYPE")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, **auth)
        if ZERO_GPU:
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL, dtype=dtypes[dtype_name],
                low_cpu_mem_usage=True, **auth
            )
            model = PeftModel.from_pretrained(base, ADAPTER_MODEL, **auth)
            # ZeroGPU requires placement on CUDA at module level.
            model.to("cuda")
        else:
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL, dtype=dtypes[dtype_name],
                device_map="auto" if device == "cuda" else {"": "cpu"},
                low_cpu_mem_usage=True, **auth
            )
            model = PeftModel.from_pretrained(base, ADAPTER_MODEL, **auth)
        model.eval()
        if tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer has no EOS token")
        MODEL, TOKENIZER = model, tokenizer
        return MODEL, TOKENIZER


def infer(trace: str):
    """One model inference. No recovery tool calls or external state changes."""
    with INFERENCE_LOCK:
        model, tokenizer = load_model()
        inputs = tokenizer(build_prompt(trace), return_tensors="pt")
        count = inputs["input_ids"].shape[1]
        if count > MAX_INPUT_TOKENS:
            raise ValueError(f"Input exceeds {MAX_INPUT_TOKENS} tokens")
        inputs = inputs.to(model.get_input_embeddings().weight.device)
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id,
            )
        if model.get_input_embeddings().weight.device.type == "cuda":
            torch.cuda.synchronize()
        latency = round(time.perf_counter() - start, 2)
        raw = tokenizer.decode(output[0][count:], skip_special_tokens=True).strip()
        return raw, latency


if ZERO_GPU:
    # The ZeroGPU runtime handles virtual CUDA placement and GPU allocation.
    # This branch has not been validated on hosted ZeroGPU hardware.
    load_model()
    infer = spaces.GPU(duration=60)(infer)


def diagnose_agent(trace: str):
    if not trace or not trace.strip():
        return "Enter a synthetic execution trace.", {}, ""
    if len(trace) > MAX_INPUT_CHARS:
        return f"Input exceeds {MAX_INPUT_CHARS:,} characters.", {}, ""
    try:
        raw, latency = infer(trace)
        review = review_diagnosis(trace, recover_json(raw))
        review["response_time_seconds"] = latency
        return summarize_review(review), review, raw
    except Exception as exc:
        # Do not expose credentials, internal paths or trace inputs in the UI.
        print(f"AgentDoctor inference failed ({type(exc).__name__}).", flush=True)
        review = review_diagnosis(trace, None)
        review["issues"] = [
            f"Inference unavailable ({type(exc).__name__}). Check runtime configuration."
        ]
        return summarize_review(review), review, ""


with gr.Blocks(title="AgentDoctor AI — advisory prototype") as demo:
    gr.Markdown("# AgentDoctor AI")
    gr.Markdown("Diagnose agent execution traces and review proposed recovery actions. "
                "**Research prototype · Human review required · No automatic execution.**")
    with gr.Row():
        with gr.Column(scale=1):
            trace_input = gr.Textbox(
                label="Agent execution trace",
                lines=15,
                value=EXAMPLES[0],
                placeholder="Include the objective, tools, constraints and numbered observations.",
            )
            diagnose_button = gr.Button("Diagnose agent", variant="primary")
            gr.Examples(examples=[[example] for example in EXAMPLES],
                        inputs=[trace_input], cache_examples=False,
                        label="Synthetic examples")
        with gr.Column(scale=1):
            summary_output = gr.Textbox(
                label="Diagnosis and review", lines=15, interactive=False
            )
            structured_output = gr.JSON(label="Structured diagnosis and checks")
    with gr.Accordion("Raw generated output", open=False):
        raw_output = gr.Textbox(label="Model completion (unverified)",
                                lines=8, interactive=False)
    gr.ClearButton([trace_input, summary_output, structured_output, raw_output])
    gr.Markdown(
        "**Use only synthetic or sanitized data.** A response passing basic checks "
        "can still contain incorrect or unsafe suggestions. Review every recommendation "
        "with an authorized human before acting."
    )
    diagnose_button.click(
        fn=diagnose_agent, inputs=[trace_input],
        outputs=[summary_output, structured_output, raw_output],
    )


if __name__ == "__main__":
    share = os.getenv("AGENTDOCTOR_SHARE", "0") == "1"
    user = os.getenv("AGENTDOCTOR_USERNAME")
    password = os.getenv("AGENTDOCTOR_PASSWORD")
    if bool(user) != bool(password):
        raise ValueError("Set both AGENTDOCTOR_USERNAME and AGENTDOCTOR_PASSWORD, or neither.")
    if share and (not user or not password or len(password) < 8):
        raise ValueError("A public Gradio share requires a username and password of at least 8 characters.")
    demo.queue().launch(
        share=share,
        auth=(user, password) if user and password else None,
    )
