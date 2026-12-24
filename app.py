"""Streamlit demo comparing QLoRA fine-tuned Qwen2.5-1.5B-Instruct and TF-IDF."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import joblib
import streamlit as st
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = ROOT_DIR / "outputs" / "qlora-adapter"
TFIDF_PATH = ROOT_DIR / "models" / "tfidf.joblib"
PROMPT_TEMPLATE_PATH = ROOT_DIR / "configs" / "prompt_template.txt"
COMPARISON_TABLE_PATH = ROOT_DIR / "results" / "comparison_table.md"
EVAL_RESULTS_PATH = ROOT_DIR / "results" / "eval_results.json"
MAX_SEQ_LENGTH = 512
MAX_NEW_TOKENS = 30

EXAMPLE_TICKETS = [
    {
        "label": "Payment failed on renewal",
        "subject": "Duplicate charge on monthly invoice",
        "body": "Hello, I noticed two charges of $49 on my credit card statement for this month's subscription renewal. Could you please review my billing history and refund the duplicate payment?",
    },
    {
        "label": "VPN & SSO login error",
        "subject": "Unable to authenticate via company SSO",
        "body": "Since this morning I get an 'Invalid SAML assertion' error whenever I try to log in to the internal dashboard or connect to the corporate VPN. Clearing browser cookies did not help.",
    },
    {
        "label": "Production API 503 outage",
        "subject": "Service unavailable across EU region",
        "body": "Our monitoring alerts show that all API endpoints in eu-west-1 have been returning HTTP 503 errors for the past 15 minutes. Is there an active incident or scheduled maintenance?",
    },
    {
        "label": "Damaged item return",
        "subject": "Requesting replacement for cracked monitor",
        "body": "My order #84920 arrived today, but the monitor screen has a crack in the upper-left corner. I would like to return the damaged unit and receive a replacement.",
    },
    {
        "label": "Enterprise pricing inquiry",
        "subject": "Volume licensing for 120 seats",
        "body": "We are evaluating your platform for our 120-person support team and would like a quote for annual enterprise licensing, including SLA options and onboarding.",
    },
]


def select_inference_device_and_dtype() -> tuple[str, torch.dtype]:
    """Use fp32 on CPU, or fp16/bf16 if CUDA or MPS is available."""
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return "cuda", torch.bfloat16 if major >= 8 else torch.float16
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


@st.cache_resource(show_spinner="Loading TF-IDF baseline...")
def load_tfidf_model() -> Any:
    """Load the saved TF-IDF + LogisticRegression pipeline."""
    return joblib.load(TFIDF_PATH)


@st.cache_resource(show_spinner="Loading Qwen2.5-1.5B-Instruct + LoRA adapter (first load may take a minute)...")
def load_llm_model() -> tuple[Any, Any, str]:
    """Load base model without quantization, merge LoRA adapter, and return (model, tokenizer, device)."""
    device, dtype = select_inference_device_and_dtype()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from_pretrained_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_kwarg = "dtype" if "dtype" in from_pretrained_params else "torch_dtype"
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        **{dtype_kwarg: dtype},
    )
    peft_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    merged_model = peft_model.merge_and_unload()
    merged_model.to(device)
    merged_model.eval()
    if hasattr(merged_model, "generation_config"):
        merged_model.generation_config.temperature = None
        merged_model.generation_config.top_p = None
        merged_model.generation_config.top_k = None
    return merged_model, tokenizer, device


def get_valid_labels(tfidf_model: Any) -> list[str]:
    """Load the 10 valid category labels."""
    if EVAL_RESULTS_PATH.exists():
        data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
        return list(data["valid_labels"])
    return sorted(tfidf_model.classes_.tolist())


def format_ticket_text(subject: str, body: str) -> str:
    """Combine subject and body in the same format used during training."""
    subj = subject.strip()
    body_clean = body.strip()
    if subj and body_clean:
        return f"Subject: {subj}\n\n{body_clean}"
    return subj or body_clean


def parse_llm_json(raw_output: str, valid_labels: set[str]) -> str:
    """Parse {"category": "..."} JSON; return 'invalid output' on failure."""
    try:
        parsed = json.loads(raw_output.strip())
    except json.JSONDecodeError:
        return "invalid output"
    if not isinstance(parsed, dict):
        return "invalid output"
    cat = parsed.get("category")
    if isinstance(cat, str) and cat in valid_labels:
        return cat
    return "invalid output"


def predict_llm(
    model: Any,
    tokenizer: Any,
    device: str,
    prompt: str,
    valid_labels: set[str],
) -> tuple[str, str, float]:
    """Run greedy decoding and return (category_or_invalid, raw_output, elapsed_seconds)."""
    start = time.perf_counter()
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    ).to(device)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    raw_output = tokenizer.decode(output_ids[0, input_len:], skip_special_tokens=True)
    elapsed = time.perf_counter() - start
    return parse_llm_json(raw_output, valid_labels), raw_output, elapsed


def main() -> None:
    st.set_page_config(page_title="Support Ticket Classifier", layout="centered")
    st.title("Support Ticket Classifier")
    st.caption("Compare a QLoRA fine-tuned Qwen2.5-1.5B-Instruct model against a TF-IDF + Logistic Regression baseline.")

    tfidf_model = load_tfidf_model()
    valid_labels = get_valid_labels(tfidf_model)
    valid_labels_set = set(valid_labels)
    prompt_template = PROMPT_TEMPLATE_PATH.read_text(encoding="utf-8").strip()

    if "ticket_subject" not in st.session_state:
        st.session_state.ticket_subject = ""
    if "ticket_body" not in st.session_state:
        st.session_state.ticket_body = ""

    st.subheader("Example tickets")
    cols = st.columns(len(EXAMPLE_TICKETS))
    for col, ex in zip(cols, EXAMPLE_TICKETS):
        if col.button(ex["label"], use_container_width=True):
            st.session_state.ticket_subject = ex["subject"]
            st.session_state.ticket_body = ex["body"]

    subject = st.text_input("Ticket Subject", key="ticket_subject")
    body = st.text_area("Ticket Body", height=160, key="ticket_body")

    if st.button("Classify", type="primary"):
        ticket_text = format_ticket_text(subject, body)
        if not ticket_text:
            st.warning("Please enter a ticket subject or body.")
        else:
            t0 = time.perf_counter()
            tfidf_pred = str(tfidf_model.predict([ticket_text])[0])
            tfidf_time = time.perf_counter() - t0

            llm_model, tokenizer, device = load_llm_model()
            prompt = prompt_template.format(
                categories=", ".join(valid_labels),
                ticket_text=ticket_text,
            )
            llm_pred, raw_output, llm_time = predict_llm(
                llm_model, tokenizer, device, prompt, valid_labels_set
            )

            col_llm, col_tfidf = st.columns(2)
            with col_llm:
                st.metric("Fine-Tuned LLM (Qwen2.5-1.5B QLoRA)", llm_pred)
                st.caption(f"Inference time: {llm_time:.2f}s (device: {device})")
                st.code(raw_output.strip(), language="json")
            with col_tfidf:
                st.metric("TF-IDF + Logistic Regression", tfidf_pred)
                st.caption(f"Inference time: {tfidf_time * 1000:.2f}ms")

    with st.expander("About this project"):
        if COMPARISON_TABLE_PATH.exists():
            st.markdown(COMPARISON_TABLE_PATH.read_text(encoding="utf-8"))
        st.markdown(
            "The fine-tuned LLM learned reliable JSON output formatting "
            "(99.8% valid JSON vs. 2.1% for the zero-shot base model), but it scored "
            "lower macro F1 (0.351) than the TF-IDF baseline (0.508) on this noisy dataset."
        )
        st.markdown(
            "**Dataset credit:** [`Tobi-Bueck/customer-support-tickets`]"
            "(https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) "
            "(English subset, `cc-by-nc-4.0` license — non-commercial use)."
        )


if __name__ == "__main__":
    main()
