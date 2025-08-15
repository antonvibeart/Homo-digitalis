# homo-digitalis — Persona Engine (Python)

A compact, practical **human digital twin** prototype:

- Capture user **traces** (texts/events)
- Distill **style anchors** & **temperament**
- Store **episodic memory** with embeddings
- Retrieve context and answer **in that style** with an LLM
- Simple **feedback loop** (like/dislike)
- **Identity wallet** (HMAC-signed JSON)

> Default embeddings: **intfloat/multilingual-e5-large** (great multilingual semantics; heavier).  
> LLM: **gpt-4o-mini** by default (changeable in code).

---

## Quickstart

### Requirements
- Python **3.10+**
- Git
- An **OpenAI API key** (`OPENAI_API_KEY`)

### Install
```bash
# clone
git clone https://github.com/<your-username>/homo-digitalis.git
cd homo-digitalis

# create venv
python -m venv venv
# macOS/Linux:
source venv/bin/activate
# Windows:
# venv\Scripts\activate

# install deps (preferred)
pip install -r requirements.txt
# or install directly (if you don't use requirements.txt):
# pip install openai sentence-transformers numpy nltk torch
