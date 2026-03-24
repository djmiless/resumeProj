"""
Gradio demo app for the local Resume & Job Match Generator.

Constraints:
- Local-only: uses Ollama on http://localhost:11434 (no external APIs).
- Checks Ollama reachability before launching the app.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr

# Ensure we can import from ../src when running `python demo/app.py`.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import keyword_match_score  # noqa: E402
from src.ollama_client import OllamaUnavailableError, assert_ollama_reachable, generate  # noqa: E402
from src.prompt_templates import build_prompt  # noqa: E402


# Required: verify Ollama is reachable at the top of any file that calls it.
assert_ollama_reachable()


_SECTION_HEADERS = ("TAILORED_BULLETS:", "SKILL_GAPS:", "MATCH_SCORE:")


def _extract_section(text: str, header: str) -> str:
    """
    Extract a section body from the model output based on an exact header line.
    """
    text = (text or "").replace("\r\n", "\n")
    start = text.find(header)
    if start == -1:
        return ""

    after_header = text[start + len(header) :]
    # Find the next header occurrence to bound this section.
    next_starts = [after_header.find(h) for h in _SECTION_HEADERS if h != header]
    next_starts = [i for i in next_starts if i != -1]
    end = min(next_starts) if next_starts else len(after_header)
    return after_header[:end].strip()


def _parse_model_output(text: str) -> Tuple[str, str, Optional[float]]:
    """
    Parse the model output into bullets, skill gaps, and an optional match score.
    """
    bullets = _extract_section(text, "TAILORED_BULLETS:")
    gaps = _extract_section(text, "SKILL_GAPS:")
    score_raw = _extract_section(text, "MATCH_SCORE:")

    score = None
    if score_raw:
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", score_raw)
        if m:
            try:
                score = float(m.group(1))
            except ValueError:
                score = None
    return bullets, gaps, score


def run_match(resume_text: str, job_description: str) -> Tuple[str, str, str]:
    """
    Generate tailored bullets + skill gaps, then compute similarity before/after.
    """
    resume_text = (resume_text or "").strip()
    job_description = (job_description or "").strip()

    if not resume_text or not job_description:
        msg = "Please paste both a resume and a job description."
        return msg, msg, msg

    before = keyword_match_score(resume_text, job_description)

    try:
        prompt = build_prompt(resume_text, job_description)
        output = generate(prompt)
    except OllamaUnavailableError as e:
        err = str(e)
        return err, err, err

    bullets, gaps, model_score = _parse_model_output(output)
    bullets_for_eval = bullets if bullets else output
    after = keyword_match_score(bullets_for_eval, job_description)

    score_text_lines = [
        f"Similarity (manual TF-IDF + PyTorch cosine): before={before:.3f}, after={after:.3f}, lift={after - before:+.3f}",
    ]
    if model_score is not None:
        score_text_lines.append(f"Model MATCH_SCORE: {model_score}/10")
    else:
        score_text_lines.append("Model MATCH_SCORE: (not parsed)")

    bullets_out = bullets if bullets else output
    gaps_out = gaps if gaps else "(Skill gaps section not parsed; see full output in bullets box.)"
    return bullets_out, gaps_out, "\n".join(score_text_lines)


def build_app() -> gr.Blocks:
    """
    Create the Gradio UI for interactive local generation + evaluation.
    """
    with gr.Blocks(title="Resume & Job Match Generator (Local)") as demo:
        gr.Markdown("## Resume & Job Match Generator (Local)\nPaste your resume and a job description to generate tailored bullets and a skill gap analysis using local Ollama + Llama 3.")

        with gr.Row():
            resume_in = gr.Textbox(label="Resume", lines=18, placeholder="Paste your resume text here...")
            jd_in = gr.Textbox(label="Job Description", lines=18, placeholder="Paste the job description here...")

        submit = gr.Button("Generate Match Output", variant="primary")

        bullets_out = gr.Textbox(label="Tailored Resume Bullets", lines=12)
        gaps_out = gr.Textbox(label="Skill Gap Analysis", lines=8)
        score_out = gr.Textbox(label="Match Score (Similarity Before vs After)", lines=4)

        submit.click(fn=run_match, inputs=[resume_in, jd_in], outputs=[bullets_out, gaps_out, score_out])

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860)

