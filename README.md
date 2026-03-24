# Resume & Job Match Generator (Local)

This project is a **fully local** AI pipeline that takes a resume and a job description, then uses **Llama 3 (8B) via Ollama** to generate tailored resume bullet points, a skill gap analysis, and a match score. It also includes an evaluation step that measures keyword alignment improvements using **manual TF-IDF** and **PyTorch cosine similarity** (no scikit-learn).

## Prerequisites

- Python **3.10+**
- [Ollama](https://ollama.com) installed
- Llama 3 model pulled locally:

```bash
ollama pull llama3
```

Make sure Ollama is running before generation:

```bash
ollama serve
```

## Setup

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

- Drop your **LinkedIn Job Postings** CSV into the `data/` folder.
- The notebooks will produce:
  - `data/cleaned_postings.csv`
  - `data/generated_results.csv`

## Run the notebooks (in order)

Start Jupyter:

```bash
jupyter notebook
```

Then run these notebooks top-to-bottom:

1. `notebooks/01_data_prep.ipynb`
2. `notebooks/02_generation.ipynb` (requires Ollama running)
3. `notebooks/03_evaluation.ipynb`

## Launch the demo UI

With Ollama running:

```bash
python demo/app.py
```

Then open the local Gradio URL shown in your terminal (by default it binds to `127.0.0.1:7860`).

# resumeProj

