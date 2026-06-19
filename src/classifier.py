"""
classifier.py — Classifies incoming customer messages into one of three personas:
  • Technical Expert
  • Frustrated User
  • Business Executive
Uses Gemini with structured JSON output for deterministic classification.
"""

import json
import os

import google.genai as genai
from google.genai import types

from src.config import GEMINI_API_KEY, GENERATION_MODEL

# ─── Persona constants ─────────────────────────────────────────────────────────
PERSONA_TECHNICAL = "Technical Expert"
PERSONA_FRUSTRATED = "Frustrated User"
PERSONA_EXECUTIVE = "Business Executive"

VALID_PERSONAS = [PERSONA_TECHNICAL, PERSONA_FRUSTRATED, PERSONA_EXECUTIVE]

_SYSTEM_INSTRUCTION = (
    "You are an advanced classification engine. Analyze the sentiment, vocabulary, "
    "and tone of the incoming support message and classify it into exactly one of "
    "three customer personas:\n"
    f"1. '{PERSONA_TECHNICAL}': Uses technical jargon, asks about APIs, code, configs, "
    "error codes, or system architecture.\n"
    f"2. '{PERSONA_FRUSTRATED}': Uses emotional language, exclamation marks, urgency words, "
    "or expresses clear dissatisfaction.\n"
    f"3. '{PERSONA_EXECUTIVE}': Focuses on business impact, ROI, SLAs, timelines, "
    "or high-level outcomes — minimal technical detail.\n\n"
    "Return your answer strictly in the requested JSON structure."
)

_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "persona": {
            "type": "STRING",
            "enum": VALID_PERSONAS,
        },
        "confidence": {"type": "NUMBER"},
        "reasoning": {"type": "STRING"},
    },
    "required": ["persona", "confidence", "reasoning"],
}


def classify_customer_persona(user_message: str) -> dict:
    """
    Classify *user_message* into one of the three support personas.

    Returns a dict with keys:
        persona     – one of VALID_PERSONAS
        confidence  – float 0‒1
        reasoning   – brief explanation from the model
    """
    if not GEMINI_API_KEY:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to your .env file."
        )

    client = genai.Client(api_key=GEMINI_API_KEY)

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=_RESPONSE_SCHEMA,
            temperature=0.1,
        ),
    )

    result = json.loads(response.text)

    # Safety guard — ensure persona is always valid
    if result.get("persona") not in VALID_PERSONAS:
        result["persona"] = PERSONA_FRUSTRATED

    return result


# ─── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        "Our production API key stopped working with a 401 Unauthorized error. Check logs immediately.",
        "This is ridiculous! I've been waiting an hour and nothing works!!!",
        "We need a timeline for when the billing dispute will be resolved. Our SLA is at risk.",
    ]
    for msg in samples:
        out = classify_customer_persona(msg)
        print(f"\nMessage : {msg[:60]}…")
        print(f"Persona : {out['persona']}  (confidence={out['confidence']:.2f})")
        print(f"Reason  : {out['reasoning']}")
