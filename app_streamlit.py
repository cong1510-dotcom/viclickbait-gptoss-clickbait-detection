# -*- coding: utf-8 -*-
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = Path(__file__).parent
OUTPUTS_DIR = BASE_DIR / 'outputs'

st.set_page_config(page_title='ViClickbait Detector', page_icon='📰', layout='wide')
st.title('📰 Dự đoán tiêu đề Clickbait tiếng Việt')
st.caption('Demo sau khi train: Transformer baselines, Ensemble hoặc GPT-OSS QLoRA')

@st.cache_resource
def load_seq_model(model_dir: str):
    tok=AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model=AutoModelForSequenceClassification.from_pretrained(model_dir)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device); model.eval()
    return model, tok, device

@st.cache_resource
def load_gptoss_adapter(adapter_dir: str):
    import sys
    sys.path.append(str(BASE_DIR/'scripts'))
    from gptoss_utils import load_adapter_model
    cfg=json.loads((Path(adapter_dir)/'viclickbait_adapter_config.json').read_text(encoding='utf-8'))
    model, tok = load_adapter_model(cfg.get('base_model_id','openai/gpt-oss-20b'), adapter_dir, load_in_4bit=True)
    return model, tok, cfg

def pred_seq(model, tok, device, text, max_length=256):
    enc=tok(text, return_tensors='pt', truncation=True, padding='max_length', max_length=max_length)
    enc={k:v.to(device) for k,v in enc.items()}
    with torch.no_grad():
        probs=torch.softmax(model(**enc).logits, dim=1).detach().cpu().numpy()[0]
    return probs

def draw_probs(labels, probs, title='Xác suất dự đoán'):
    fig, ax = plt.subplots(figsize=(5,3))
    ax.bar(labels, probs)
    ax.set_ylim(0,1)
    ax.set_title(title)
    for i,p in enumerate(probs):
        ax.text(i, p+0.02, f'{p*100:.1f}%', ha='center')
    st.pyplot(fig)

# detect available models
seq_options=[]
for folder in ['phobert_base_v2','phobert_base_original','xlm_roberta_base']:
    p=OUTPUTS_DIR/folder/'final_model'
    if p.exists(): seq_options.append(folder)
if (OUTPUTS_DIR/'transformer_ensemble').exists(): seq_options.append('transformer_ensemble')
if (OUTPUTS_DIR/'gptoss_qlora'/'final_adapter').exists(): seq_options.append('gptoss_qlora')

with st.sidebar:
    st.header('Mô hình')
    if not seq_options:
        st.warning('Chưa thấy model đã train trong outputs/.')
    model_choice=st.selectbox('Chọn mô hình demo', seq_options or ['chưa có model'])
    st.markdown('**Nhãn:** 0 = Không clickbait, 1 = Clickbait')
    res_path=OUTPUTS_DIR/'comparison'/'all_model_results.csv'
    if res_path.exists():
        st.subheader('Kết quả so sánh')
        st.dataframe(pd.read_csv(res_path), use_container_width=True)

sample = st.selectbox('Ví dụ nhanh', [
    '',
    'Bạn sẽ không tin điều gì đã xảy ra sau đó',
    'Chính phủ công bố chính sách mới về giáo dục trong năm nay',
    'Sự thật bất ngờ phía sau vụ việc đang gây bão mạng',
    'Đội tuyển Việt Nam chuẩn bị cho trận đấu tiếp theo'
])
text=st.text_area('Nhập tiêu đề cần kiểm tra:', value=sample, height=100)
if st.button('Dự đoán'):
    if not text.strip():
        st.warning('Vui lòng nhập tiêu đề.')
    elif model_choice=='chưa có model':
        st.error('Chưa có model để demo. Hãy train trước.')
    elif model_choice=='transformer_ensemble':
        probs=[]; detail=[]
        for m in ['phobert_base_v2','xlm_roberta_base']:
            p=OUTPUTS_DIR/m/'final_model'
            if not p.exists():
                st.error(f'Thiếu model {m}: {p}'); st.stop()
            model,tok,device=load_seq_model(str(p))
            pr=pred_seq(model,tok,device,text,256)
            probs.append(pr); detail.append((m,pr))
        avg=np.mean(probs,axis=0)
        pred=int(avg.argmax())
        st.success('Không clickbait ✅' if pred==0 else 'Clickbait 🚨')
        st.metric('Độ tin cậy', f'{avg[pred]*100:.2f}%')
        draw_probs(['Không CB','Clickbait'], avg, 'Ensemble Soft Voting')
        st.write('Chi tiết từng model')
        for name,pr in detail: st.write(name, {'Không CB':float(pr[0]), 'Clickbait':float(pr[1])})
    elif model_choice=='gptoss_qlora':
        import sys
        sys.path.append(str(BASE_DIR/'scripts'))
        from gptoss_utils import predict_logprob
        adapter=OUTPUTS_DIR/'gptoss_qlora'/'final_adapter'
        model,tok,cfg=load_gptoss_adapter(str(adapter))
        pred, prob, scores=predict_logprob(model,tok,text,max_length=int(cfg.get('max_length',384)),fewshot=False)
        st.success('Không clickbait ✅' if pred==0 else 'Clickbait 🚨')
        st.metric('Độ tin cậy', f'{prob[pred]*100:.2f}%')
        draw_probs(['Không CB','Clickbait'], [prob[0],prob[1]], 'GPT-OSS QLoRA')
        st.write('Log-prob scores:', scores)
    else:
        p=OUTPUTS_DIR/model_choice/'final_model'
        model,tok,device=load_seq_model(str(p))
        max_len=256
        cfgp=OUTPUTS_DIR/model_choice/'run_config.json'
        if cfgp.exists():
            cfg=json.loads(cfgp.read_text(encoding='utf-8')); max_len=int(cfg.get('max_length',256))
        pr=pred_seq(model,tok,device,text,max_len)
        pred=int(pr.argmax())
        st.success('Không clickbait ✅' if pred==0 else 'Clickbait 🚨')
        st.metric('Độ tin cậy', f'{pr[pred]*100:.2f}%')
        draw_probs(['Không CB','Clickbait'], pr, model_choice)
