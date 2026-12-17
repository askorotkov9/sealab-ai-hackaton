"""Safe deterministic Fast-Path NLU with strict 100% token coverage routing.

Design principle: NEVER produce a silent false positive.
Fast-path only accepts a query when:
1. No substitution triggers, negations, or ambiguous wording are present.
2. Exactly one quantity + unit is extracted cleanly.
3. Exactly one product/category matches unambiguously.
4. 100% of remaining non-stopword tokens are covered by matched attributes.
Otherwise, the router escalates the query to the LLM matcher with explicit reasons.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .models import BaseUnit, ParsedQuery
from .solver import normalize_quantity_and_unit


@dataclass
class FastPathDecision:
    can_resolve: bool
    parsed: Optional[ParsedQuery] = None
    router_reasons: list[str] = field(default_factory=list)
    extracted_qty: Optional[float] = None
    extracted_unit: Optional[BaseUnit] = None


def _normalize_text(text: str) -> str:
    s = text.lower().replace("ё", "е")
    # Normalize Latin C/c before 0/1 to Cyrillic с (e.g. C1 -> с1)
    s = re.sub(r"\bc\s*([012])\b", r"с\1", s)
    # Normalize whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _build_unit_pattern(unit_aliases: dict[str, list[str]]) -> re.Pattern:
    all_units: list[str] = []
    for aliases in unit_aliases.values():
        all_units.extend(aliases)
    # Longest first so "миллилитров" matches before "л"
    all_units.sort(key=len, reverse=True)
    escaped = "|".join(re.escape(u) for u in all_units)
    return re.compile(
        rf"(?<![a-zа-я0-9.,])(\d+(?:[.,]\d+)?)\s*({escaped})(?![a-zа-я0-9])",
        re.IGNORECASE,
    )


def _phrase_pattern(phrase: str) -> re.Pattern:
    esc = re.escape(phrase)
    return re.compile(rf"(?<![a-zа-я0-9]){esc}(?![a-zа-я0-9])", re.IGNORECASE)


class FastPathNLU:
    def __init__(self, synonyms_path: Path | str):
        with open(synonyms_path, encoding="utf-8") as f:
            self.data = json.load(f)

        gr = self.data["global_rules"]
        self.stop_words: set[str] = {w.lower().replace("ё", "е") for w in gr.get("stop_words", [])}
        self.sub_triggers: list[str] = [t.lower().replace("ё", "е") for t in gr.get("substitution_triggers", [])]
        self.neg_triggers: list[str] = [t.lower().replace("ё", "е") for t in gr.get("negation_triggers", [])]
        self.phrase_quantities: dict[str, dict] = {
            k.lower().replace("ё", "е"): v for k, v in gr.get("phrase_quantities", {}).items()
        }
        self.unit_pattern = _build_unit_pattern(gr["unit_aliases"])
        self.categories: dict = self.data["categories"]

    def _extract_quantity(self, norm: str) -> tuple[Optional[float], Optional[BaseUnit], list[tuple[int, int]], list[str]]:
        reasons: list[str] = []
        spans: list[tuple[int, int]] = []
        results: list[tuple[float, BaseUnit]] = []

        # 1. Phrase quantities ("полкило", "полтора литра", "десяток")
        for phrase in sorted(self.phrase_quantities, key=len, reverse=True):
            for m in _phrase_pattern(phrase).finditer(norm):
                if any(not (m.end() <= s or m.start() >= e) for s, e in spans):
                    continue
                spec = self.phrase_quantities[phrase]
                results.append((float(spec["quantity"]), spec["unit"]))
                spans.append((m.start(), m.end()))

        # 2. Numeric quantity + unit ("750 г", "12 л", "3,2 л" — NOT "3,2%")
        for m in self.unit_pattern.finditer(norm):
            if any(not (m.end() <= s or m.start() >= e) for s, e in spans):
                continue
            raw_num = float(m.group(1).replace(",", "."))
            raw_unit = m.group(2)
            qty, unit = normalize_quantity_and_unit(raw_num, raw_unit)
            if qty is not None and unit is not None:
                results.append((qty, unit))
                spans.append((m.start(), m.end()))

        # 3. Implicit piece count for eggs without explicit "шт" (e.g. "45 куриных яиц С1")
        if not results:
            egg_m = re.search(
                r"(?<![a-zа-я0-9.,])(\d+)(?=\s+(?:курин\w*|перепелин\w*)?\s*яиц\b)",
                norm,
                re.IGNORECASE,
            )
            if egg_m:
                results.append((float(int(egg_m.group(1))), "pcs"))
                spans.append((egg_m.start(1), egg_m.end(1)))

        if len(results) == 0:
            reasons.append("quantity_not_found")
            return None, None, spans, reasons
        if len(results) > 1:
            reasons.append("multiple_quantities_found")
            return results[0][0], results[0][1], spans, reasons
        return results[0][0], results[0][1], spans, reasons

    def _mask_spans(self, text: str, spans: list[tuple[int, int]]) -> str:
        chars = list(text)
        for s, e in spans:
            for i in range(s, min(e, len(chars))):
                chars[i] = " "
        return "".join(chars)

    def _find_matches(self, text: str, phrases: list[str]) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for p in sorted(phrases, key=len, reverse=True):
            p_norm = p.lower().replace("ё", "е")
            for m in _phrase_pattern(p_norm).finditer(text):
                if any(not (m.end() <= s or m.start() >= e) for s, e in spans):
                    continue
                spans.append((m.start(), m.end()))
        return spans

    def analyze(self, text: str) -> FastPathDecision:
        norm = _normalize_text(text)
        reasons: list[str] = []

        # Always extract quantity/unit first (even if we route to LLM, useful for offline fallback)
        qty, unit, qty_spans, qty_reasons = self._extract_quantity(norm)
        reasons.extend(qty_reasons)

        # Check substitution triggers
        for trig in self.sub_triggers:
            if _phrase_pattern(trig).search(norm):
                reasons.append(f"substitution_trigger:{trig}")
                break

        # Check negation / strict triggers
        for trig in self.neg_triggers:
            if _phrase_pattern(trig).search(norm):
                reasons.append(f"negation_trigger:{trig}")
                break

        if reasons:
            return FastPathDecision(
                can_resolve=False,
                router_reasons=reasons,
                extracted_qty=qty,
                extracted_unit=unit,
            )

        # Mask quantity span so numbers like "3.2%" don't collide with quantities
        work = self._mask_spans(norm, qty_spans)

        # Match product aliases across all categories
        cat_hits: list[tuple[str, str, list[tuple[int, int]]]] = []
        for cat_name, cat_cfg in self.categories.items():
            for prod_key, aliases in cat_cfg["product_aliases"].items():
                spans = self._find_matches(work, aliases)
                if spans:
                    cat_hits.append((cat_name, prod_key, spans))

        # Deduplicate if multiple products in same/different categories matched
        if len(cat_hits) == 0:
            return FastPathDecision(
                can_resolve=False,
                router_reasons=["no_product_matched"],
                extracted_qty=qty,
                extracted_unit=unit,
            )
        if len(cat_hits) > 1:
            # Prefer longest matched span only if it strictly contains the shorter one
            all_same = False
            best_hit = max(cat_hits, key=lambda h: sum(e - s for s, e in h[2]))
            b_spans = best_hit[2]
            if all(
                all(any(bs <= s and e <= be for bs, be in b_spans) for s, e in h[2])
                for h in cat_hits
            ):
                cat_hits = [best_hit]
                all_same = True
            if not all_same:
                return FastPathDecision(
                    can_resolve=False,
                    router_reasons=[f"ambiguous_products:{','.join(h[1] for h in cat_hits)}"],
                    extracted_qty=qty,
                    extracted_unit=unit,
                )

        cat_name, prod_key, prod_spans = cat_hits[0]
        cat_cfg = self.categories[cat_name]

        # Mask product spans and extract attributes within this category
        # Note: some product phrases also imply attributes (e.g. "филе грудки" -> cut=breast_fillet),
        # so we match attributes on `work` (before masking product) AND track all covered spans.
        covered_spans = list(prod_spans)
        matched_attrs: dict[str, set[str]] = {}
        for attr_name, val_map in cat_cfg.get("attributes", {}).items():
            for val_key, aliases in val_map.items():
                spans = self._find_matches(work, aliases)
                if spans:
                    matched_attrs.setdefault(attr_name, set()).add(val_key)
                    covered_spans.extend(spans)

        # Conflict check: two different values for the same attribute (e.g. both 3.2% and 2.5%)
        for attr_name, vals in matched_attrs.items():
            if len(vals) > 1:
                return FastPathDecision(
                    can_resolve=False,
                    router_reasons=[f"conflicting_attribute:{attr_name}"],
                    extracted_qty=qty,
                    extracted_unit=unit,
                )

        # Check 100% token coverage on remaining text
        residual = self._mask_spans(work, covered_spans)
        residual_tokens = [
            tok for tok in re.findall(r"[a-zа-я0-9%.,/-]+", residual)
            if tok.strip(".,!?;:-") and tok.strip(".,!?;:-") not in self.stop_words
        ]
        if residual_tokens:
            return FastPathDecision(
                can_resolve=False,
                router_reasons=[f"uncovered_tokens:{','.join(residual_tokens)}"],
                extracted_qty=qty,
                extracted_unit=unit,
            )

        # Filter offers in this category by product + matched attributes
        exact_ids: list[str] = []
        for oid, spec in cat_cfg["offers"].items():
            if spec.get("product") != prod_key:
                continue
            ok = True
            for attr_name, vals in matched_attrs.items():
                val = next(iter(vals))
                if spec.get(attr_name) != val:
                    ok = False
                    break
            if ok:
                exact_ids.append(oid)

        if not exact_ids:
            return FastPathDecision(
                can_resolve=False,
                router_reasons=["no_offer_matched_attributes"],
                extracted_qty=qty,
                extracted_unit=unit,
            )

        # Safety check: if a category has multiple distinct sub-types (e.g. milk fat 3.2 vs 2.5,
        # eggs C1 vs C0) and user omitted a key distinguishing attribute, route to LLM to be safe.
        offer_profiles = {
            tuple(sorted((k, v) for k, v in cat_cfg["offers"][oid].items()))
            for oid in exact_ids
        }
        if len(offer_profiles) > 1:
            return FastPathDecision(
                can_resolve=False,
                router_reasons=["underspecified_attributes_multiple_variants"],
                extracted_qty=qty,
                extracted_unit=unit,
            )

        return FastPathDecision(
            can_resolve=True,
            parsed=ParsedQuery(
                requested_quantity=qty,
                unit=unit,
                exact_offer_ids=sorted(exact_ids),
                analog_offer_ids=[],
                nlu_source="fast_path",
                router_reasons=["fast_path_100pct_covered"],
            ),
            router_reasons=["fast_path_100pct_covered"],
            extracted_qty=qty,
            extracted_unit=unit,
        )
