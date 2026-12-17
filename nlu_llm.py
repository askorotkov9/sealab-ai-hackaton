"""OpenRouter LLM NLU matcher with strict JSON Schema + full 50-item catalog context."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

import requests
from pydantic import BaseModel, Field

from .models import CatalogItem, ParsedQuery
from .solver import normalize_quantity_and_unit


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o-mini"


class LLMExtractionPayload(BaseModel):
    raw_quantity: Optional[float] = Field(
        default=None, description="Numeric quantity requested in the text (e.g., 750 for '750 г', 1.5 for 'полтора литра')."
    )
    raw_unit: Optional[str] = Field(
        default=None, description="Unit as written/normalized: one of kg, g, l, ml, pcs, or null if missing."
    )
    exact_offer_ids: list[str] = Field(
        default_factory=list,
        description="Catalog offer_ids matching ALL explicit product requirements (ignoring stock and price).",
    )
    analog_offer_ids: list[str] = Field(
        default_factory=list,
        description="Catalog offer_ids allowed ONLY by explicit substitution permission in the request.",
    )
    no_match_reason: Optional[str] = Field(
        default=None,
        description="Short Russian reason if exact_offer_ids is empty (e.g. 'в каталоге нет безлактозного молока').",
    )


JSON_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "procurement_nlu",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "raw_quantity": {"type": ["number", "null"]},
                "raw_unit": {"type": ["string", "null"]},
                "exact_offer_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "analog_offer_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "no_match_reason": {"type": ["string", "null"]},
            },
            "required": [
                "raw_quantity",
                "raw_unit",
                "exact_offer_ids",
                "analog_offer_ids",
                "no_match_reason",
            ],
            "additionalProperties": False,
        },
    },
}


PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "nlu_system_prompt.txt"


def build_system_prompt(catalog: list[CatalogItem]) -> str:
    catalog_lines = [
        f"{c.offer_id} | {c.category} | {c.name} | unit={c.base_unit}"
        for c in catalog
    ]
    catalog_block = "\n".join(catalog_lines)
    template = PROMPT_PATH.read_text(encoding="utf-8")
    return template.format(catalog_block=catalog_block)


class OpenRouterNLU:
    def __init__(
        self,
        catalog: list[CatalogItem],
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 30,
    ):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "").strip()
        self.model = model or os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        self.timeout = timeout
        self.valid_ids = {c.offer_id for c in catalog}
        self.system_prompt = build_system_prompt(catalog)

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _call_api(self, user_text: str, use_strict_schema: bool = True) -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://autosnab.local",
            "X-Title": "AutoSnab Procurement Assistant",
        }
        payload: dict = {
            "model": self.model,
            "temperature": 0.0,
            "seed": 42,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Запрос: {user_text}"},
            ],
        }
        if use_strict_schema:
            payload["response_format"] = JSON_SCHEMA_FORMAT
        else:
            payload["response_format"] = {"type": "json_object"}

        resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=self.timeout)
        if resp.status_code == 400 and use_strict_schema:
            # Fallback if a specific OpenRouter model doesn't support strict json_schema
            return self._call_api(user_text, use_strict_schema=False)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        # Strip markdown fences if any model wraps JSON
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[-1]
            if content.endswith("```"):
                content = content.rsplit("```", 1)[0]
        return json.loads(content.strip())

    def parse(self, text: str, router_reasons: list[str]) -> ParsedQuery:
        last_err: Optional[Exception] = None
        for attempt in range(2):
            try:
                raw = self._call_api(text, use_strict_schema=True)
                parsed_llm = LLMExtractionPayload(**raw)
                qty, unit = normalize_quantity_and_unit(parsed_llm.raw_quantity, parsed_llm.raw_unit)
                exact_ids = [oid for oid in parsed_llm.exact_offer_ids if oid in self.valid_ids]
                analog_ids = [
                    oid
                    for oid in parsed_llm.analog_offer_ids
                    if oid in self.valid_ids and oid not in set(exact_ids)
                ]
                return ParsedQuery(
                    requested_quantity=qty,
                    unit=unit,
                    exact_offer_ids=exact_ids,
                    analog_offer_ids=analog_ids,
                    nlu_source="llm",
                    router_reasons=router_reasons,
                    no_match_reason=parsed_llm.no_match_reason,
                )
            except Exception as exc:
                last_err = exc
                if attempt == 0:
                    time.sleep(0.5)
        raise RuntimeError(f"OpenRouter NLU failed after retries: {last_err}")
