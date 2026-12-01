FROM python:3.12-slim

# Non-root user required by Hugging Face Spaces (UID 1000)
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    FON_PRELOAD=1 \
    PORT=7860

WORKDIR /home/user/app

COPY --chown=user requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user fon_translator ./fon_translator
RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 7860

CMD ["sh", "-c", "uvicorn fon_translator.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
