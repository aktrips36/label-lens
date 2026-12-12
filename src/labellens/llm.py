"""Thin wrappers around the Groq API: label OCR (vision) and JSON chat completions."""

from __future__ import annotations

import base64
import json
import os
import re

from . import config

_client = None


def client():
    global _client
    if _client is None:
        from groq import Groq

        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not set. Add it to the .env file.")
        _client = Groq(max_retries=4, timeout=90)
    return _client


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group())


def chat_json(system: str, user: str, model: str = config.TEXT_MODEL, max_tokens: int = 6000) -> dict:
    resp = client().chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.1,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    return _parse_json(resp.choices[0].message.content)


OCR_PROMPT = """You read product packaging photos.
Find the INGREDIENTS list (for cosmetics it may be headed Ingredients, Composition or INCI).
Return JSON only:
{"product_name": string or null,
 "product_type": "food" | "cosmetic" | "other",
 "ingredients_text": the ingredient list transcribed exactly as printed, keeping brackets, codes and percentages; null if no ingredient list is visible}
Do not add, translate, or correct ingredients."""


def extract_label(image_bytes: bytes, mime: str = "image/png") -> dict:
    b64 = base64.b64encode(image_bytes).decode()
    resp = client().chat.completions.create(
        model=config.VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": OCR_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }],
        temperature=0,
        max_tokens=2000,
    )
    return _parse_json(resp.choices[0].message.content)
