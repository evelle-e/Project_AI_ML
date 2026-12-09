FROM python:3.12-slim

# Hugging Face Spaces run the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    MODEL_FILE=/home/user/model/final_model.pt \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only torch: the default build pulls several GB of GPU libraries the Space can't use
RUN pip install --no-cache-dir --user torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download the fine-tuned model and the DistilBERT tokenizer/config while building,
# so the Space starts quickly and doesn't depend on a download when it wakes up
RUN python -c "\
from huggingface_hub import hf_hub_download; \
from transformers import AutoConfig, AutoTokenizer; \
hf_hub_download('evellee/distilBERT_finetuned', 'final_model.pt', local_dir='/home/user/model'); \
AutoConfig.from_pretrained('distilbert-base-uncased'); \
AutoTokenizer.from_pretrained('distilbert-base-uncased')"

COPY --chown=user . .
EXPOSE 7860
CMD ["python", "space_main.py"]
