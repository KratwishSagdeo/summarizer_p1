---
title: AI Article Summarizer
emoji: 📰
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 4.36.1
app_file: app.py
pinned: false
license: mit
---

# 📰 AI Article Summarizer

An interactive web application that uses **HuggingFace Transformers** and **Gradio** to generate concise, high-quality summaries of long articles.

## 🚀 Live Demo

Deployed on **HuggingFace Spaces** — click the **App** tab above to try it!

---

## 🧠 Model

**[facebook/bart-large-cnn](https://huggingface.co/facebook/bart-large-cnn)**

BART (Bidirectional and Auto-Regressive Transformer) fine-tuned on the **CNN/DailyMail** news summarization dataset. It produces _abstractive_ summaries — rewritten in its own words rather than copied phrases.

---

## ✨ Features

- 📝 Accepts any long article as input
- ⚡ Generates concise abstractive summaries using BART
- 🎛️ Interactive controls to experiment with:
  - `max_length` — upper bound on summary tokens
  - `min_length` — lower bound on summary tokens
  - `length_penalty` — shapes output length distribution
  - `num_beams` — beam search width (quality vs. speed)
- 📊 Displays live statistics: word count, compression ratio, processing time
- 🗒️ Three built-in sample articles for quick testing

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| NLP Model | `facebook/bart-large-cnn` (HuggingFace) |
| ML Framework | PyTorch + HuggingFace Transformers |
| Web UI | Gradio 4.x |
| Deployment | HuggingFace Spaces |

---

## 📦 Local Setup

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/article-summarizer.git
cd article-summarizer

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
python app.py
```

Open [http://localhost:7860](http://localhost:7860) in your browser.

---

## 🎛️ Parameter Guide

| Parameter | Effect | Suggested Values |
|-----------|--------|-----------------|
| `max_length` | Hard cap on output tokens | 100–150 (short), 200–300 (long) |
| `min_length` | Prevents overly short summaries | 30–50 (short), 60–100 (long) |
| `length_penalty` | >1 favors longer output | 0.7 (shorter), 1.0 (neutral), 2.0 (longer) |
| `num_beams` | Beam search width | 4 (default), 6–8 (higher quality) |

---

## 🗂️ Project Structure

```
article-summarizer/
├── app.py              # Main Gradio application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## 📖 How It Works

1. User pastes an article into the text box
2. The article is passed to the BART model's `pipeline("summarization")`
3. The model encodes the full article with its bidirectional encoder
4. The autoregressive decoder generates a summary token-by-token using beam search
5. The summary is displayed alongside compression statistics

---

## 🚀 Deploy to HuggingFace Spaces

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces)
2. Choose **Gradio** as the SDK
3. Push this repository to the Space:

```bash
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/article-summarizer
git push space main
```

The Space will automatically install dependencies and launch the app.

---

## 📄 License

MIT — feel free to use, modify, and distribute.
