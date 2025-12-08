import os
import json
import logging
from enum import Enum
from typing import List

import google.generativeai as genai
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# -------------------------------------------------------------------
# Environment & config
# -------------------------------------------------------------------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    # Fail fast with a clear error if API key is missing
    raise RuntimeError("GEMINI_API_KEY is not set. Please configure it in your environment.")

genai.configure(api_key=GEMINI_API_KEY)

# Model name configurable via env, with sensible default
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-1.5-flash")

# CORS origins configurable via env: "http://localhost:3000,http://127.0.0.1:3000"
ALLOWED_ORIGINS_ENV = os.getenv("ALLOWED_ORIGINS", "")
if ALLOWED_ORIGINS_ENV.strip():
    ALLOWED_ORIGINS = [origin.strip() for origin in ALLOWED_ORIGINS_ENV.split(",") if origin.strip()]
else:
    # Dev defaults
    ALLOWED_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]

# Initialize logger
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Initialize Gemini model once (not per request)
gemini_model = genai.GenerativeModel(GEMINI_MODEL_NAME)

# -------------------------------------------------------------------
# FastAPI app & CORS
# -------------------------------------------------------------------

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------------------------
# Request models
# -------------------------------------------------------------------

class Mode(str, Enum):
    commenter = "commenter"
    reviewer = "reviewer"


class CodeRequest(BaseModel):
    code: str = Field(..., min_length=1, description="Source code to analyze")
    language: str = Field(..., min_length=1, description="Programming language of the code")
    mode: Mode = Field(default=Mode.commenter, description="Operation mode: commenter or reviewer")


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def _safe_get_response_text(response) -> str:
    """
    Extract text from a Gemini response object in a defensive way.
    """
    if not response:
        return ""

    # Most common case
    if hasattr(response, "text") and response.text:
        return response.text

    # Fallback: inspect candidates
    try:
        if getattr(response, "candidates", None):
            candidate = response.candidates[0]
            if getattr(candidate, "content", None) and getattr(candidate.content, "parts", None):
                parts = candidate.content.parts
                if parts and getattr(parts[0], "text", None):
                    return parts[0].text or ""
    except Exception as e:
        logger.warning("Failed to parse response candidates: %s", e)

    return ""


def _strip_markdown_fences(raw_text: str) -> str:
    """
    Strip ``` and optional ```json fences from model output.
    """
    text = raw_text.strip()
    if text.startswith("```"):
        # Split on ``` and take the inner part
        parts = text.split("```", 2)
        if len(parts) >= 2:
            text = parts[1]
        # Remove leading 'json' if present
        text = text.lstrip()
        if text.lower().startswith("json"):
            text = text[4:].lstrip()
    return text.strip("` \n")


def _parse_reviewer_output(raw_text: str) -> dict:
    """
    Parse reviewer output, preferring JSON but falling back to plain text.
    Always returns a dict with keys: summary (str), suggestions (List[str]).
    """
    cleaned = _strip_markdown_fences(raw_text)

    # Try strict JSON first
    try:
        parsed = json.loads(cleaned)
        summary = parsed.get("summary", "No summary")
        suggestions = parsed.get("suggestions", [])
    except Exception:
        # Fallback: treat as plain text lines
        lines = [line.strip("-• \n") for line in cleaned.splitlines() if line.strip()]
        summary = lines[0] if lines else "No summary"
        suggestions = lines[1:] if len(lines) > 1 else []

    # Normalize summary
    if not isinstance(summary, str):
        summary = str(summary)

    # Normalize suggestions to List[str]
    if not isinstance(suggestions, list):
        suggestions = [str(suggestions)]
    else:
        suggestions = [str(s).strip() for s in suggestions if str(s).strip()]

    return {
        "summary": summary or "No summary",
        "suggestions": suggestions,
    }


# -------------------------------------------------------------------
# Routes
# -------------------------------------------------------------------

@app.get("/")
def health_check():
    return {"status": "ok"}


@app.post("/comment")
async def process_code(req: CodeRequest):
    """
    Multi-mode endpoint:
    - commenter: return inline commented code
    - reviewer: return structured review (summary + suggestions)
    """
    if req.mode == Mode.commenter:
        prompt = f"""
        Add concise inline comments for this {req.language} code.
        Keep comments clear and minimal, and do not modify the code's logic.

        Code:
        {req.code}
        """.strip()

        try:
            response = gemini_model.generate_content(prompt)
            text = _safe_get_response_text(response)
        except Exception as e:
            logger.exception("Error while generating comments: %s", e)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Error generating comments from the AI model.",
            )

        return {
            "commented_code": text or "// No comments generated"
        }

    elif req.mode == Mode.reviewer:
        prompt = f"""
        Review this {req.language} code and provide:
        - A short summary of what it does
        - Suggestions for improvements
        - Any bugs or issues
        - Security concerns if any

        Return output ONLY in valid JSON with keys:
        summary (string), suggestions (array of strings).

        Code:
        {req.code}
        """.strip()

        try:
            response = gemini_model.generate_content(prompt)
            raw_text = _safe_get_response_text(response)
        except Exception as e:
            logger.exception("Error while generating review: %s", e)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Error generating review from the AI model.",
            )

        if not raw_text:
            logger.warning("Empty response from model in reviewer mode.")
            return {
                "summary": "No summary (model returned empty response)",
                "suggestions": [],
            }

        review = _parse_reviewer_output(raw_text)
        return review

    # This branch should never be hit due to Enum validation on `mode`
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Invalid mode. Use 'commenter' or 'reviewer'.",
    )
