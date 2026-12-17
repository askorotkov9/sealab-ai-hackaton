"""Main hybrid procurement pipeline: Fast-Path NLU -> LLM Router -> Deterministic Solver."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv

from .models import BasketResult, CatalogItem, ParsedQuery, ProcurementResult, SupplierTariff
from .nlu_fastpath import FastPathNLU
from .nlu_llm import OpenRouterNLU
from .solver import DEFAULT_TARIFFS, index_catalog, load_catalog, solve_basket, solve_single_request


PipelineMode = Literal["hybrid", "llm_only", "fast_path_only"]


class ProcurementPipeline:
    def __init__(
        self,
        catalog_path: Path | str,
        synonyms_path: Path | str,
        mode: PipelineMode = "hybrid",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        load_dotenv()
        self.catalog: list[CatalogItem] = load_catalog(catalog_path)
        self.catalog_by_id: dict[str, CatalogItem] = index_catalog(self.catalog)
        self.mode: PipelineMode = mode
        self.fast_path = FastPathNLU(synonyms_path)
        self.llm = OpenRouterNLU(self.catalog, api_key=api_key, model=model)

    def parse_query(self, text: str) -> ParsedQuery:
        if self.mode == "llm_only":
            if not self.llm.is_configured:
                raise RuntimeError("OPENROUTER_API_KEY is required in llm_only mode.")
            return self.llm.parse(text, router_reasons=["forced_llm_only"])

        fp = self.fast_path.analyze(text)
        if fp.can_resolve and fp.parsed is not None:
            return fp.parsed

        if self.mode == "hybrid" and self.llm.is_configured:
            try:
                return self.llm.parse(text, router_reasons=fp.router_reasons)
            except Exception as exc:
                return ParsedQuery(
                    requested_quantity=fp.extracted_qty,
                    unit=fp.extracted_unit,
                    exact_offer_ids=[],
                    analog_offer_ids=[],
                    nlu_source="offline_fallback",
                    router_reasons=fp.router_reasons + [f"llm_error:{type(exc).__name__}"],
                    no_match_reason="Сервис LLM временно недоступен; запрос требует семантического разбора.",
                )

        # Offline fallback (no API key or fast_path_only mode): never produce false positives
        return ParsedQuery(
            requested_quantity=fp.extracted_qty,
            unit=fp.extracted_unit,
            exact_offer_ids=[],
            analog_offer_ids=[],
            nlu_source="offline_fallback",
            router_reasons=fp.router_reasons + ["llm_not_configured"],
            no_match_reason=(
                "Запрос содержит нестандартные условия или отсутствующие в каталоге характеристики "
                "(для полного разбора подключите OPENROUTER_API_KEY)."
            ),
        )

    def process_one(self, request_id: str, text: str) -> ProcurementResult:
        parsed = self.parse_query(text)
        return solve_single_request(request_id, text, parsed, self.catalog_by_id)

    def process_batch(
        self, requests_list: list[dict], max_workers: int = 6
    ) -> list[ProcurementResult]:
        if max_workers <= 1 or len(requests_list) <= 1:
            return [self.process_one(r["request_id"], r["text"]) for r in requests_list]

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(self.process_one, r["request_id"], r["text"])
                for r in requests_list
            ]
            return [f.result() for f in futures]

    def process_basket(
        self,
        text: str,
        tariffs: Optional[dict[str, SupplierTariff]] = None,
    ) -> BasketResult:
        """Split a multi-item order (by newline, ';', or ' и ') and optimize total basket."""
        parts = [
            p.strip(" ,.;")
            for p in re.split(r"[\n;]+|\s+и\s+", text.strip())
            if p.strip(" ,.;")
        ]
        parsed_items = [(p, self.parse_query(p)) for p in parts]
        return solve_basket(parsed_items, self.catalog_by_id, tariffs or DEFAULT_TARIFFS)
