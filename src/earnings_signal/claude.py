from __future__ import annotations

import json
import os
from typing import Any

from anthropic import Anthropic

SYSTEM_PROMPT = """You are a buy-side equity analyst. Extract transcript signals conservatively.
Return valid JSON only. Do not infer facts not present in the transcript. Distinguish prepared remarks
from Q&A and treat boilerplate optimism as neutral."""


def analyze_with_claude(transcript: str, model: str | None = None) -> dict[str, Any]:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not configured")
    selected_model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")
    client = Anthropic()
    message = client.messages.create(
        model=selected_model,
        max_tokens=1800,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": "Extract overall sentiment, guidance direction, capex tone, Q&A defensiveness, "
            "three exact cautious quotes, and the biggest narrative shift. Transcript:\n\n" + transcript,
        }],
    )
    text = "".join(block.text for block in message.content if getattr(block, "type", "") == "text")
    return json.loads(text)

