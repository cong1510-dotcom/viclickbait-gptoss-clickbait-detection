#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

PROMPT_TEMPLATE = (
    "Bạn là hệ thống phát hiện clickbait tiếng Việt.\n"
    "Quy ước nhãn:\n"
    "0 = Không clickbait\n"
    "1 = Clickbait\n\n"
    "Tiêu đề: {text}\n\n"
    "Chỉ trả về đúng một nhãn 0 hoặc 1.\n"
    "Nhãn:"
)

FEWSHOT_PREFIX = (
    "Bạn là hệ thống phát hiện clickbait tiếng Việt.\n"
    "Quy ước nhãn:\n"
    "0 = Không clickbait\n"
    "1 = Clickbait\n\n"
    "Ví dụ 1:\nTiêu đề: Chính phủ công bố chính sách mới về giáo dục\nNhãn: 0\n\n"
    "Ví dụ 2:\nTiêu đề: Bạn sẽ không tin điều gì đã xảy ra sau đó\nNhãn: 1\n\n"
    "Ví dụ 3:\nTiêu đề: Đội tuyển Việt Nam chuẩn bị cho trận đấu tiếp theo\nNhãn: 0\n\n"
    "Ví dụ 4:\nTiêu đề: Sự thật bất ngờ phía sau vụ việc đang gây bão mạng\nNhãn: 1\n\n"
    "Bây giờ hãy phân loại tiêu đề sau. Chỉ trả về đúng một nhãn 0 hoặc 1.\n\n"
    "Tiêu đề: {text}\nNhãn:"
)

LABEL_TEXT = {0: " 0", 1: " 1"}

def load_tokenizer(model_or_adapter):
    tok = AutoTokenizer.from_pretrained(model_or_adapter, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = 'left'
    return tok

def load_base_model(model_name: str, load_in_4bit: bool = False):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_fast=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # GPT-OSS đã có sẵn MXFP4 quantization trong config.
    # Không truyền BitsAndBytesConfig nữa để tránh lỗi:
    # Mxfp4Config vs BitsAndBytesConfig.
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )

    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def load_adapter_model(base_model_name, adapter_dir, load_in_4bit=True):
    tok=load_tokenizer(adapter_dir)
    base=load_base_model(base_model_name, load_in_4bit=load_in_4bit)
    model=PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tok

def score_label_logprob(model, tokenizer, prompt_text, label_text, max_length=384):
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_text = prompt_text + label_text
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(full_ids) > max_length:
        resp_ids = tokenizer.encode(label_text, add_special_tokens=False)
        keep = max_length - len(resp_ids)
        prompt_ids = prompt_ids[:keep]
        full_ids = prompt_ids + resp_ids
    resp_start = len(prompt_ids)
    device = next(model.parameters()).device
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
    log_probs = torch.nn.functional.log_softmax(logits[0], dim=-1)
    total=0.0; n=max(1, len(full_ids)-resp_start)
    for i in range(resp_start, len(full_ids)):
        total += log_probs[i-1, full_ids[i]].item()
    return total/n

def predict_logprob(model, tokenizer, text, max_length=384, fewshot=False):
    prompt = (FEWSHOT_PREFIX if fewshot else PROMPT_TEMPLATE).format(text=text)
    scores={label: score_label_logprob(model, tokenizer, prompt, lt, max_length=max_length) for label, lt in LABEL_TEXT.items()}
    pred=max(scores, key=scores.get)
    vec=torch.tensor([scores[0], scores[1]], dtype=torch.float32)
    probs=torch.softmax(vec, dim=0).tolist()
    return pred, {0:probs[0],1:probs[1]}, scores
