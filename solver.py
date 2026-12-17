"""Deterministic procurement solver: single-item optimization + multi-item basket optimization."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Iterable, Optional

from .explainer import (
    build_analog_explanation,
    build_exact_explanation,
    build_no_match_explanation,
    fmt_qty,
    fmt_rub,
)
from .models import (
    BaseUnit,
    BasketResult,
    BasketSupplierSummary,
    CatalogItem,
    OfferEvaluation,
    ParsedQuery,
    ProcurementResult,
    SupplierTariff,
)


DEFAULT_TARIFFS: dict[str, SupplierTariff] = {
    "S1": SupplierTariff(supplier_id="S1", min_order_rub=600, delivery_rub=200),
    "S2": SupplierTariff(supplier_id="S2", min_order_rub=600, delivery_rub=350),
    "S3": SupplierTariff(supplier_id="S3", min_order_rub=1000, delivery_rub=0),
    "S4": SupplierTariff(supplier_id="S4", min_order_rub=1000, delivery_rub=300),
    "S5": SupplierTariff(supplier_id="S5", min_order_rub=0, delivery_rub=0),
}


def load_catalog(path: Path | str) -> list[CatalogItem]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [CatalogItem(**item) for item in raw]


def index_catalog(items: Iterable[CatalogItem]) -> dict[str, CatalogItem]:
    return {item.offer_id: item for item in items}


def normalize_quantity_and_unit(
    raw_quantity: Optional[float], raw_unit: Optional[str]
) -> tuple[Optional[float], Optional[BaseUnit]]:
    if raw_quantity is None or raw_quantity <= 0 or not raw_unit:
        return None, None
    u = raw_unit.strip().lower().rstrip(".")
    if u in {"kg", "кг", "кило", "килограмм", "килограмма", "килограммов", "кэгэ"}:
        return round(float(raw_quantity), 6), "kg"
    if u in {"g", "г", "гр", "грамм", "грамма", "граммов"}:
        return round(float(raw_quantity) / 1000.0, 6), "kg"
    if u in {"l", "л", "литр", "литра", "литров"}:
        return round(float(raw_quantity), 6), "l"
    if u in {"ml", "мл", "миллилитр", "миллилитра", "миллилитров"}:
        return round(float(raw_quantity) / 1000.0, 6), "l"
    if u in {"pcs", "шт", "штук", "штуки", "штука"}:
        return round(float(raw_quantity), 6), "pcs"
    return None, None


def evaluate_candidates(
    catalog_by_id: dict[str, CatalogItem],
    offer_ids: list[str],
    requested_qty: float,
    unit: BaseUnit,
    match_level: str,
) -> list[OfferEvaluation]:
    """Return all feasible offers covering requested_qty, sorted by (total_rub, offer_id)."""
    seen: set[str] = set()
    evals: list[OfferEvaluation] = []
    for oid in offer_ids:
        if oid in seen or oid not in catalog_by_id:
            continue
        seen.add(oid)
        item = catalog_by_id[oid]
        if item.base_unit != unit:
            continue
        packs = math.ceil(requested_qty / item.pack_quantity - 1e-12)
        if packs <= 0 or packs > item.stock_packs:
            continue
        fact_qty = round(packs * item.pack_quantity, 6)
        surplus = round(max(0.0, fact_qty - requested_qty), 6)
        total_rub = round(packs * item.pack_price_rub, 6)
        if abs(total_rub - round(total_rub)) < 1e-6:
            total_rub = int(round(total_rub))
        evals.append(
            OfferEvaluation(
                offer_id=item.offer_id,
                supplier_id=item.supplier_id,
                name=item.name,
                category=item.category,
                pack_quantity=item.pack_quantity,
                pack_price_rub=item.pack_price_rub,
                stock_packs=item.stock_packs,
                packs=packs,
                quantity=fact_qty,
                unit=unit,
                surplus=surplus,
                total_rub=total_rub,
                match_level=match_level,  # type: ignore[arg-type]
            )
        )
    evals.sort(key=lambda e: (e.total_rub, e.offer_id))
    return evals


def solve_single_request(
    request_id: str,
    text: str,
    parsed: ParsedQuery,
    catalog_by_id: dict[str, CatalogItem],
) -> ProcurementResult:
    """Apply exact->analog->no_match business rules deterministically."""
    qty = parsed.requested_quantity
    unit = parsed.unit

    exact_items = [catalog_by_id[oid] for oid in parsed.exact_offer_ids if oid in catalog_by_id]
    analog_items = [
        catalog_by_id[oid]
        for oid in parsed.analog_offer_ids
        if oid in catalog_by_id and oid not in set(parsed.exact_offer_ids)
    ]

    if qty is not None and qty > 0 and unit is not None:
        exact_evals = evaluate_candidates(catalog_by_id, parsed.exact_offer_ids, qty, unit, "exact")
        if exact_evals:
            chosen = exact_evals[0]
            top3 = exact_evals[:3]
            return ProcurementResult(
                request_id=request_id,
                status="exact",
                offer_id=chosen.offer_id,
                packs=chosen.packs,
                quantity=chosen.quantity,
                unit=chosen.unit,
                total_rub=chosen.total_rub,
                request_text=text,
                requested_quantity=qty,
                offer_name=chosen.name,
                supplier_id=chosen.supplier_id,
                pack_quantity=chosen.pack_quantity,
                stock_packs=chosen.stock_packs,
                surplus=chosen.surplus,
                explanation=build_exact_explanation(chosen, qty, top3),
                alternatives=top3,
                nlu_source=parsed.nlu_source,
                router_reasons=parsed.router_reasons,
            )

        analog_ids_clean = [oid for oid in parsed.analog_offer_ids if oid not in set(parsed.exact_offer_ids)]
        analog_evals = evaluate_candidates(catalog_by_id, analog_ids_clean, qty, unit, "analog")
        if analog_evals:
            chosen = analog_evals[0]
            top3 = analog_evals[:3]
            return ProcurementResult(
                request_id=request_id,
                status="analog",
                offer_id=chosen.offer_id,
                packs=chosen.packs,
                quantity=chosen.quantity,
                unit=chosen.unit,
                total_rub=chosen.total_rub,
                request_text=text,
                requested_quantity=qty,
                offer_name=chosen.name,
                supplier_id=chosen.supplier_id,
                pack_quantity=chosen.pack_quantity,
                stock_packs=chosen.stock_packs,
                surplus=chosen.surplus,
                explanation=build_analog_explanation(chosen, qty, exact_items, top3),
                alternatives=top3,
                nlu_source=parsed.nlu_source,
                router_reasons=parsed.router_reasons,
            )

    return ProcurementResult(
        request_id=request_id,
        status="no_match",
        offer_id=None,
        packs=None,
        quantity=None,
        unit=unit,
        total_rub=None,
        request_text=text,
        requested_quantity=qty,
        explanation=build_no_match_explanation(
            qty, unit, exact_items, analog_items, parsed.no_match_reason
        ),
        alternatives=[],
        nlu_source=parsed.nlu_source,
        router_reasons=parsed.router_reasons,
    )


def solve_basket(
    parsed_items: list[tuple[str, ParsedQuery]],
    catalog_by_id: dict[str, CatalogItem],
    tariffs: Optional[dict[str, SupplierTariff]] = None,
) -> BasketResult:
    """Bonus Scenario 3: Exact global optimization of a multi-item basket with supplier min-orders & delivery."""
    tariffs = tariffs or DEFAULT_TARIFFS
    if not parsed_items:
        return BasketResult(feasible=False, explanation="Корзина пуста.")

    nlu_sources: dict[str, int] = {}
    per_item_options: list[list[OfferEvaluation]] = []
    for text, parsed in parsed_items:
        nlu_sources[parsed.nlu_source] = nlu_sources.get(parsed.nlu_source, 0) + 1
        if parsed.requested_quantity is None or parsed.unit is None:
            return BasketResult(
                feasible=False,
                nlu_sources=nlu_sources,
                explanation=f"Не удалось разобрать позицию «{text}» — неполная корзина не оформляется.",
            )
        cands = evaluate_candidates(
            catalog_by_id, parsed.exact_offer_ids, parsed.requested_quantity, parsed.unit, "exact"
        )
        if not cands:
            cands = evaluate_candidates(
                catalog_by_id, parsed.analog_offer_ids, parsed.requested_quantity, parsed.unit, "analog"
            )
        if not cands:
            reason = parsed.no_match_reason or "Нет допустимого предложения с достаточным остатком."
            return BasketResult(
                feasible=False,
                nlu_sources=nlu_sources,
                explanation=f"Позиция «{text}»: {reason}",
            )
        for ev in cands:
            ev.nlu_source = parsed.nlu_source
        per_item_options.append(cands)

    best_combo: Optional[tuple[OfferEvaluation, ...]] = None
    best_key: Optional[tuple[float, tuple[str, ...]]] = None
    best_totals: tuple[float, float, float] = (0.0, 0.0, 0.0)

    for combo in itertools.product(*per_item_options):
        # Check combined stock if two basket lines pick the same offer_id
        packs_by_offer: dict[str, int] = {}
        stock_ok = True
        for ev in combo:
            packs_by_offer[ev.offer_id] = packs_by_offer.get(ev.offer_id, 0) + ev.packs
            if packs_by_offer[ev.offer_id] > catalog_by_id[ev.offer_id].stock_packs:
                stock_ok = False
                break
        if not stock_ok:
            continue

        # Aggregate per supplier
        by_sup: dict[str, float] = {}
        for ev in combo:
            by_sup[ev.supplier_id] = by_sup.get(ev.supplier_id, 0.0) + float(ev.total_rub)

        min_ok = True
        delivery_total = 0.0
        for sid, goods_sum in by_sup.items():
            t = tariffs.get(sid, SupplierTariff(supplier_id=sid, min_order_rub=0, delivery_rub=0))
            if goods_sum + 1e-6 < t.min_order_rub:
                min_ok = False
                break
            delivery_total += t.delivery_rub
        if not min_ok:
            continue

        goods_total = sum(by_sup.values())
        grand_total = goods_total + delivery_total
        key = (round(grand_total, 6), tuple(ev.offer_id for ev in combo))
        if best_key is None or key < best_key:
            best_key = key
            best_combo = combo
            best_totals = (goods_total, delivery_total, grand_total)

    if best_combo is None:
        return BasketResult(
            feasible=False,
            nlu_sources=nlu_sources,
            explanation=(
                "Не удалось собрать допустимую корзину: ни одна комбинация поставщиков "
                "не проходит минимальные суммы заказов или ограничения по остаткам."
            ),
        )

    grouped: dict[str, list[OfferEvaluation]] = {}
    for ev in best_combo:
        grouped.setdefault(ev.supplier_id, []).append(ev)

    summaries: list[BasketSupplierSummary] = []
    for sid in sorted(grouped):
        items = grouped[sid]
        t = tariffs.get(sid, SupplierTariff(supplier_id=sid, min_order_rub=0, delivery_rub=0))
        g_sum = sum(float(x.total_rub) for x in items)
        summaries.append(
            BasketSupplierSummary(
                supplier_id=sid,
                goods_rub=g_sum,
                min_order_rub=t.min_order_rub,
                delivery_rub=t.delivery_rub,
                subtotal_rub=g_sum + t.delivery_rub,
                items=items,
            )
        )

    goods_total, delivery_total, grand_total = best_totals
    sup_list = ", ".join(
        f"{s.supplier_id} (товары {fmt_rub(s.goods_rub)}, доставка {fmt_rub(s.delivery_rub)})"
        for s in summaries
    )
    explanation = (
        f"Оптимальная корзина собрана у {len(summaries)} поставщик(ов): {sup_list}. "
        f"Товары: {fmt_rub(goods_total)}, доставка: {fmt_rub(delivery_total)}, "
        f"итого: {fmt_rub(grand_total)}."
    )
    return BasketResult(
        feasible=True,
        goods_total_rub=goods_total,
        delivery_total_rub=delivery_total,
        grand_total_rub=grand_total,
        suppliers=summaries,
        nlu_sources=nlu_sources,
        explanation=explanation,
    )
