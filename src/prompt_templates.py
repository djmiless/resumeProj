"""
Prompt templates for the local Resume & Job Match Generator.

This module is intentionally lightweight and contains no network calls.
"""

from __future__ import annotations


# System prompt telling the model how to behave and what to return.
SYSTEM_PROMPT = """You are an expert resume coach and ATS optimization specialist.
You tailor resumes to match a job description honestly and clearly.

Rules:
- Use ONLY information that is already present in the provided resume. Do not invent employers, titles, dates, tools, metrics, certifications, degrees, or projects.
- You may rephrase and reorganize to better highlight relevant experience.
- Use strong action verbs and incorporate keywords from the job description when they truthfully match the resume.
- Keep bullets concise and impact-oriented (1 line each when possible).

Return your answer in the following EXACT format (no extra sections):

TAILORED_BULLETS:
- <bullet 1>
- <bullet 2>
- <bullet 3>
- <bullet 4>
(optionally add up to 2 more bullets)

SKILL_GAPS:
- <missing skill 1>
- <missing skill 2>
- <missing skill 3>
(optionally add up to 2 more missing skills)

MATCH_SCORE:
<single number from 0 to 10, may include one decimal>
"""


def build_prompt(resume_text: str, job_description: str) -> str:
    """
    Build the full prompt that includes the system instructions, the resume,
    and the job description in a consistent, parseable layout.
    """
    resume_text = (resume_text or "").strip()
    job_description = (job_description or "").strip()

    return (
        f"{SYSTEM_PROMPT}\n\n"
        "RESUME:\n"
        f"{resume_text}\n\n"
        "JOB_DESCRIPTION:\n"
        f"{job_description}\n"
    )

