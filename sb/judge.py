"""Grader shared by the answer experiments: scores an answer 0/1/2 against a reference, with Claude."""
from pydantic import BaseModel
import app


class Grade(BaseModel):
    score: int  # 0 wrong, 1 partial, 2 correct
    reason: str


def grade(question, reference, answer, model=None):
    r = app.claude.messages.parse(
        model=model or app.CLAUDE_MODEL, max_tokens=4000, output_config={"effort": "low"}, output_format=Grade,
        messages=[{"role": "user", "content":
                   "Grade a student's answer against the reference answer.\n"
                   "score 2: correct, covers the key points of the reference.\n"
                   "score 1: partly correct, or correct but missing a key point.\n"
                   "score 0: wrong, or says it can't answer.\n"
                   "Judge content only, not style or length. Give a one-sentence reason.\n\n"
                   f"Question: {question}\n\nReference answer: {reference}\n\nStudent answer: {answer}"}])
    return r.parsed_output.score
