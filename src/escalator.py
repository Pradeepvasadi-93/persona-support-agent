"""
escalator.py — Escalation detection and handoff JSON generation.

Escalation triggers:
  1. Low retrieval confidence  (best cosine-similarity score < CONFIDENCE_THRESHOLD)
  2. Sensitive topic detected  (billing, legal, refunds, account deletion …)
  3. Repeated frustration      (frustrated turns >= FRUSTRATION_TURN_LIMIT)
"""

import json
from datetime import datetime, timezone

from src.config import (
    CONFIDENCE_THRESHOLD,
    SENSITIVE_KEYWORDS,
    FRUSTRATION_TURN_LIMIT,
)


# ─── Detection helpers ─────────────────────────────────────────────────────────

def _is_sensitive_topic(user_query: str) -> bool:
    """Return True if the query contains any escalation-triggering keyword."""
    query_lower = user_query.lower()
    return any(kw in query_lower for kw in SENSITIVE_KEYWORDS)


def _low_confidence(context_chunks: list[dict]) -> bool:
    """Return True if no chunk clears the similarity threshold."""
    if not context_chunks:
        return True
    best_score = max(c["score"] for c in context_chunks)
    return best_score < CONFIDENCE_THRESHOLD


def _repeated_frustration(frustrated_turn_count: int) -> bool:
    """Return True when frustration has persisted across too many turns."""
    return frustrated_turn_count >= FRUSTRATION_TURN_LIMIT


# ─── Public API ───────────────────────────────────────────────────────────────

def should_escalate(
    user_query: str,
    context_chunks: list[dict],
    persona: str,
    frustrated_turn_count: int = 0,
) -> tuple[bool, str]:
    """
    Decide whether this interaction should be escalated.

    Returns:
        (escalate: bool, reason: str)
    """
    if _low_confidence(context_chunks):
        return True, "low_retrieval_confidence"

    if _is_sensitive_topic(user_query):
        return True, "sensitive_topic_detected"

    if _repeated_frustration(frustrated_turn_count):
        return True, f"repeated_frustration_{frustrated_turn_count}_turns"

    return False, ""


def generate_handoff_json(
    user_query: str,
    persona: str,
    context_chunks: list[dict],
    conversation_history: list[dict] | None = None,
    escalation_reason: str = "unknown",
) -> str:
    """
    Build a structured JSON handoff ticket for the human agent.

    Returns a pretty-printed JSON string.
    """
    best_score = (
        max(c["score"] for c in context_chunks) if context_chunks else 0.0
    )

    # Summarise the last 6 turns for context
    recent_turns: list[dict] = []
    if conversation_history:
        for turn in conversation_history[-6:]:
            recent_turns.append({
                "role": turn.get("role", "unknown"),
                "content": turn.get("content", "")[:300],
            })

    handoff = {
        "ticket_metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "escalation_reason": escalation_reason,
            "customer_persona": persona,
        },
        "issue_summary": {
            "detected_issue": user_query[:250],
            "retrieval_confidence": round(best_score, 4),
            "sources_consulted": [c["source"] for c in context_chunks],
        },
        "conversation_snapshot": recent_turns,
        "recommended_actions": _build_recommendations(escalation_reason, persona),
    }

    return json.dumps(handoff, indent=2)


def _build_recommendations(reason: str, persona: str) -> list[str]:
    """Return a short, context-aware list of recommended next steps."""
    base = ["Review the customer's full conversation history before responding."]

    if "sensitive_topic" in reason:
        base += [
            "Verify account ownership and transaction records.",
            "Loop in the billing or finance team if a refund is requested.",
            "Do NOT make commitments without manager approval.",
        ]
    elif "low_retrieval_confidence" in reason:
        base += [
            "The knowledge base did not contain a matching article — create one if needed.",
            "Consult the internal engineering runbook for edge-case issues.",
        ]
    elif "repeated_frustration" in reason:
        base += [
            "Open with a sincere apology and acknowledge the repeated inconvenience.",
            "Offer a direct escalation path (phone call or priority queue).",
        ]

    if persona == "Technical Expert":
        base.append("Share raw logs or API trace IDs if available.")
    elif persona == "Business Executive":
        base.append("Prepare a concise impact summary and ETA before reaching out.")

    return base
