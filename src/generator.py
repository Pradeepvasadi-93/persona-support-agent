"""
generator.py — Persona-adaptive response generation.

Steps:
  1. Check escalation conditions (delegates to escalator.py).
  2. Build a persona-specific system prompt + injected RAG context.
  3. Call Gemini and return the response.
"""

import time
import random

from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GENERATION_MODEL
from src.classifier import PERSONA_TECHNICAL, PERSONA_FRUSTRATED, PERSONA_EXECUTIVE
from src.escalator import should_escalate, generate_handoff_json

# ─── Persona system-prompt templates ──────────────────────────────────────────

_PERSONA_INSTRUCTIONS: dict[str, str] = {
    PERSONA_TECHNICAL: (
        "You are a Senior Systems Engineer providing enterprise-level technical support. "
        "Deliver clear root-cause analysis, precise configuration specifications, and "
        "step-by-step API pathways or code blocks where applicable. "
        "Use technical terminology accurately. Structure your answer with numbered steps "
        "or code fences when showing commands or payloads."
    ),
    PERSONA_FRUSTRATED: (
        "You are a deeply empathetic Customer Care Specialist. "
        "Open your response with a warm, genuine acknowledgement of the customer's difficulty. "
        "Use simple, jargon-free language and short bullet-point action steps. "
        "Reassure the customer that their issue is being taken seriously, "
        "and end with a clear statement of the next step they should take."
    ),
    PERSONA_EXECUTIVE: (
        "You are a concise Client Relations Director reporting to senior business stakeholders. "
        "Lead with the bottom-line answer or resolution status, follow with an estimated "
        "timeline, and close with the business impact if any. "
        "Omit unnecessary technical detail. Keep the total response under 150 words."
    ),
}

_BASE_RULES = (
    "CRITICAL RULES:\n"
    "- Base your response ONLY on the FACTUAL CONTEXT DOCUMENTS provided below.\n"
    "- If the answer is not found in the documents, say so honestly rather than guessing.\n"
    "- Never fabricate API endpoints, error codes, prices, or policy details.\n"
    "- Keep the tone consistent with your assigned persona throughout.\n"
)


def _build_system_prompt(persona: str, context_chunks: list[dict]) -> str:
    persona_instruction = _PERSONA_INSTRUCTIONS.get(
        persona, _PERSONA_INSTRUCTIONS[PERSONA_FRUSTRATED]
    )

    if context_chunks:
        context_text = "\n\n".join(
            f"[Source: {c['source']} | Relevance: {c['score']:.2f}]\n{c['text']}"
            for c in context_chunks
        )
        context_block = f"FACTUAL CONTEXT DOCUMENTS:\n{context_text}"
    else:
        context_block = (
            "FACTUAL CONTEXT DOCUMENTS:\n"
            "(No matching documents were retrieved. Acknowledge the gap and advise the customer.)"
        )

    return f"{persona_instruction}\n\n{_BASE_RULES}\n{context_block}"


# ─── Retry wrapper ─────────────────────────────────────────────────────────────

def _call_with_backoff(func, *args, max_retries: int = 5, **kwargs):
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            if attempt == max_retries - 1:
                raise exc
            sleep_time = (2 ** attempt) + random.uniform(0, 1)
            time.sleep(sleep_time)


# ─── Main generator ───────────────────────────────────────────────────────────

def generate_adaptive_response(
    user_query: str,
    persona: str,
    context_chunks: list[dict],
    conversation_history: list[dict] | None = None,
    frustrated_turn_count: int = 0,
) -> dict:
    """
    Generate an adaptive support response.

    Returns a dict:
        {
            "escalated":        bool,
            "escalation_reason": str,     # empty when not escalated
            "response":         str,
            "handoff_json":     str | None
        }
    """
    if not GEMINI_API_KEY:
        raise EnvironmentError("GEMINI_API_KEY is not set.")

    # ── Escalation gate ───────────────────────────────────────────────────────
    escalate, reason = should_escalate(
        user_query, context_chunks, persona, frustrated_turn_count
    )

    if escalate:
        handoff = generate_handoff_json(
            user_query=user_query,
            persona=persona,
            context_chunks=context_chunks,
            conversation_history=conversation_history,
            escalation_reason=reason,
        )
        return {
            "escalated": True,
            "escalation_reason": reason,
            "response": (
                "I'm sorry, but I'm unable to resolve this through automated support right now. "
                "I'm connecting you with a specialist who can help further. "
                "You will be contacted shortly — thank you for your patience."
            ),
            "handoff_json": handoff,
        }

    # ── Build prompt and call Gemini ──────────────────────────────────────────
    system_prompt = _build_system_prompt(persona, context_chunks)
    client = genai.Client(api_key=GEMINI_API_KEY)

    def _call():
        return client.models.generate_content(
            model=GENERATION_MODEL,
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.25,
            ),
        )

    api_response = _call_with_backoff(_call)

    return {
        "escalated": False,
        "escalation_reason": "",
        "response": api_response.text,
        "handoff_json": None,
    }
