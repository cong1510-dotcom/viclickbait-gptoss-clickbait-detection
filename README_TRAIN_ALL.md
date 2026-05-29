# ViClickbait2025 — Full Source so sánh GPT-OSS fine-tuning

Source này gom toàn bộ các mô hình để train/evaluate trên cùng dữ liệu đã split `data/splits/train.csv`, `val.csv`, `test.csv`.

## Mục tiêu thực nghiệm

So sánh hiệu quả phương pháp fine-tuning GPT-OSS cho bài toán phát hiện clickbait tiếng Việt:

1. **PhoBERT Base v2** — baseline Transformer tiếng Việt.
2. **XLM-RoBERTa Base** — baseline Transformer đa ngôn ngữ.
3. **Transformer Ensemble** — Soft Voting từ PhoBERT + XLM-RoBERTa.
4. **GPT-OSS Zero-shot** — không fine-tune, chỉ prompt.
5. **GPT-OSS Few-shot** — không fine-tune, prompt có ví dụ.
6. **GPT-OSS QLoRA Fine-tuned** — mô hình chính của đề tài.

Có thêm script tùy chọn train **PhoBERT Base original** để so sánh với bản cũ.

## Cấu trúc thư mục

```text
viclickbait_compare_full_source/
├── data/splits/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── configs/model_configs.json
├── scripts/
│   ├── 00_check_env.py
│   ├── 01_data_info.py
│   ├── 10_train_transformer_baseline.py
│   ├── 20_ensemble_transformer.py
│   ├── 30_eval_gptoss_prompt.py
│   ├── 40_train_gptoss_qlora.py
│   ├── 50_compare_all_models.py
│   ├── data_utils.py
│   ├── metrics_utils.py
│   └── gptoss_utils.py
├── app_streamlit.py
├── requirements_vast.txt
├── run_*.sh
└── outputs/
```

## Cài môi trường trên Vast.ai

```bash
cd viclickbait_compare_full_source
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements_vast.txt
python scripts/00_check_env.py
```

Nếu `openai/gpt-oss-20b` yêu cầu Hugging Face token:

```bash
huggingface-cli login
# hoặc
export HF_TOKEN=hf_xxx
```

## Thứ tự chạy khuyến nghị

### 1) Kiểm tra dữ liệu

```bash
bash run_01_data_info.sh
```

### 2) Train các baseline Transformer

```bash
bash run_10_train_phobert_base_v2.sh
bash run_11_train_xlm_roberta_base.sh
bash run_20_ensemble_transformer.sh
```

Nếu muốn so sánh với PhoBERT bản cũ:

```bash
bash run_10b_train_phobert_base_original_optional.sh
```

### 3) Đánh giá GPT-OSS không fine-tune

```bash
bash run_30_eval_gptoss_zeroshot.sh
bash run_31_eval_gptoss_fewshot.sh
```

### 4) Fine-tune GPT-OSS bằng QLoRA

```bash
bash run_40_train_gptoss_qlora.sh
```

Cấu hình mặc định phù hợp Vast.ai GPU 48GB:

```text
model_name       = openai/gpt-oss-20b
max_length       = 384
batch_size       = 2
grad_accum       = 8
effective batch  = 16
epochs           = 8
learning_rate    = 1e-4
LoRA r           = 32
LoRA alpha       = 64
LoRA dropout     = 0.05
quantization     = 4-bit NF4
```

Nếu thiếu VRAM, sửa `run_40_train_gptoss_qlora.sh`:

```text
max_length = 256
batch_size = 1
grad_accum = 16
lora_r = 16
lora_alpha = 32
```

### 5) Tổng hợp bảng so sánh

```bash
bash run_50_compare_all.sh
```

Kết quả nằm ở:

```text
outputs/comparison/all_model_results.csv
outputs/comparison/final_summary_table.md
outputs/comparison/model_comparison_accuracy_f1.png
```

## Chạy tất cả

Nếu bạn có nhiều thời gian và muốn chạy toàn bộ:

```bash
bash run_all_full.sh
```

Lưu ý: GPT-OSS zero-shot/few-shot và QLoRA sẽ tốn thời gian và VRAM nhiều hơn Transformer baselines.

## Chạy Streamlit

Sau khi train xong:

```bash
bash run_streamlit.sh
```

Mở:

```text
http://SERVER_IP:8501
```

Hoặc dùng SSH tunnel:

```bash
ssh -N -p SSH_PORT root@SERVER_IP -L 8501:localhost:8501
```

rồi mở trên máy cá nhân:

```text
http://localhost:8501
```

## Ý nghĩa từng nhóm mô hình

| Nhóm | Mô hình | Mục đích |
|---|---|---|
| Baseline tiếng Việt | PhoBERT Base v2 | Kiểm tra model chuyên tiếng Việt |
| Baseline đa ngôn ngữ | XLM-RoBERTa Base | Kiểm tra khả năng đa ngôn ngữ |
| Ensemble | PhoBERT + XLM-RoBERTa | Kiểm tra soft voting có ổn định hơn không |
| GPT-OSS Prompt | Zero-shot | GPT-OSS chưa học dữ liệu clickbait |
| GPT-OSS Prompt | Few-shot | GPT-OSS có ví dụ, nhưng chưa fine-tune |
| GPT-OSS Fine-tuned | QLoRA | Phương pháp chính cần đánh giá |

## Câu thuyết trình ngắn

“Em xây dựng nhiều mốc so sánh để đánh giá hiệu quả fine-tuning GPT-OSS. Trước tiên, em dùng PhoBERT và XLM-RoBERTa làm baseline Transformer. Sau đó, em đánh giá GPT-OSS ở hai chế độ không fine-tune là zero-shot và few-shot. Cuối cùng, em fine-tune GPT-OSS bằng QLoRA để kiểm tra việc cập nhật adapter có giúp mô hình thích nghi tốt hơn với dữ liệu ViClickbait2025 hay không.”
