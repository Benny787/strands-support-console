# ⏳ Strands Support Console — Local (Ollama)

A Streamlit-based customer support assistant powered by **AWS Strands Agents** and **Ollama** for fully local LLM inference.

## Features
- 📦 **Order Tracking** — Check status & estimated delivery for fake orders
- 📚 **FAQ Search** — Answer common questions
- 🛠️ **Support Ticket Creation** — Create and log support issues
- 💬 Runs entirely **locally** using Ollama models (`llama3`, `mistral`, etc.)

## Requirements
- Python 3.9+
- [Ollama](https://ollama.com/)
- Models pulled locally via:
```bash
ollama pull llama3
```

## Install dependencies:
```bash
pip install streamlit strands-agents litellm python-dateutil
```

## Usage
Run the app:
```bash
streamlit run app.py
```
Then open your browser to:
```bash
http://localhost:8501
```

## Example Commands

status for order 456
estimate delivery for 123
what's your return policy?
please open a ticket: package arrived damaged

## Notes

- status for order 456
- estimate delivery for 123
- what's your return policy?
- please open a ticket: package arrived damaged

