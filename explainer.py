"""Deterministic human-readable Russian explanations (zero LLM hallucinations)."""
from __future__ import annotations

from typing import Optional
from .models import BaseUnit, CatalogItem, OfferEvaluation


UNIT_RU: dict[str, str] = {
    "kg": "кг",
    "l": "л",
    "pcs": "шт",
}


def fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.3f}".rstrip("0").rstrip(".")


def fmt_qty(val: float, unit: Optional[BaseUnit]) -> str:
    if unit is None:
        return fmt_num(val)
    if unit == "kg" and 0 < val < 1:
        return f"{fmt_num(val * 1000)} г"
    if unit == "l" and 0 < val < 1:
        return f"{fmt_num(val * 1000)} мл"
    return f"{fmt_num(val)} {UNIT_RU[unit]}"


def fmt_rub(val: float) -> str:
    return f"{fmt_num(val)} ₽"


def build_exact_explanation(
    chosen: OfferEvaluation,
    requested_qty: float,
    alternatives: list[OfferEvaluation],
) -> str:
    u = chosen.unit
    parts = [
        f"Точное совпадение: {chosen.name} ({chosen.offer_id}, поставщик {chosen.supplier_id}).",
        f"Потребность {fmt_qty(requested_qty, u)} закрывается {chosen.packs} уп. "
        f"по {fmt_qty(chosen.pack_quantity, u)} (итого {fmt_qty(chosen.quantity, u)}) "
        f"за {fmt_rub(chosen.total_rub)}.",
    ]
    if chosen.surplus > 1e-6:
        parts.append(f"Излишек: {fmt_qty(chosen.surplus, u)}.")
    else:
        parts.append("Излишка нет.")

    if len(alternatives) > 1:
        nxt = alternatives[1]
        diff = nxt.total_rub - chosen.total_rub
        if diff > 1e-6:
            extra = (
                f" Выгоднее ближайшего варианта {nxt.offer_id} "
                f"({nxt.packs} уп. × {fmt_qty(nxt.pack_quantity, u)} = {fmt_rub(nxt.total_rub)}) "
                f"на {fmt_rub(diff)}."
            )
            if nxt.surplus + 1e-6 < chosen.surplus:
                extra += (
                    f" При этом у {nxt.offer_id} меньше излишек "
                    f"({fmt_qty(nxt.surplus, u)} против {fmt_qty(chosen.surplus, u)})."
                )
            parts.append(extra.strip())
        else:
            parts.append(
                f"Цена равна {nxt.offer_id} ({fmt_rub(nxt.total_rub)}), "
                f"выбран меньший ID по правилу равенства."
            )
    return " ".join(parts)


def build_analog_explanation(
    chosen: OfferEvaluation,
    requested_qty: float,
    exact_items: list[CatalogItem],
    alternatives: list[OfferEvaluation],
) -> str:
    u = chosen.unit
    if exact_items:
        max_avail = max((it.max_quantity for it in exact_items if it.base_unit == u), default=0.0)
        exact_reason = (
            f"Точные предложения в каталоге не покрывают потребность {fmt_qty(requested_qty, u)} "
            f"(максимум у одного поставщика: {fmt_qty(max_avail, u)})."
        )
    else:
        exact_reason = "Точного предложения в каталоге нет."

    parts = [
        exact_reason,
        f"По явному разрешению в заявке выбран аналог: {chosen.name} "
        f"({chosen.offer_id}, поставщик {chosen.supplier_id}) — "
        f"{chosen.packs} уп. по {fmt_qty(chosen.pack_quantity, u)} = "
        f"{fmt_qty(chosen.quantity, u)} за {fmt_rub(chosen.total_rub)}.",
    ]
    if chosen.surplus > 1e-6:
        parts.append(f"Излишек: {fmt_qty(chosen.surplus, u)}.")
    if len(alternatives) > 1:
        nxt = alternatives[1]
        diff = nxt.total_rub - chosen.total_rub
        if diff > 1e-6:
            parts.append(f"Дешевле альтернативного аналога {nxt.offer_id} на {fmt_rub(diff)}.")
    return " ".join(parts)


def build_no_match_explanation(
    requested_qty: Optional[float],
    unit: Optional[BaseUnit],
    exact_items: list[CatalogItem],
    analog_items: list[CatalogItem],
    custom_reason: Optional[str] = None,
) -> str:
    if requested_qty is None or unit is None:
        return custom_reason or "Не удалось определить количество или базовую единицу измерения в запросе."

    # Check unit mismatch
    all_items = exact_items + analog_items
    if all_items and not any(it.base_unit == unit for it in all_items):
        catalog_units = sorted({UNIT_RU[it.base_unit] for it in all_items})
        return (
            f"Несовместимые единицы измерения: запрошено в {UNIT_RU[unit]}, "
            f"а в каталоге товар продаётся в {', '.join(catalog_units)}. "
            f"Пересчёт массы в объём или штуки запрещён правилами."
        )

    matching_unit_exact = [it for it in exact_items if it.base_unit == unit]
    matching_unit_analog = [it for it in analog_items if it.base_unit == unit]

    if matching_unit_exact:
        best_stock = max(matching_unit_exact, key=lambda x: x.max_quantity)
        msg = (
            f"Подходящий товар есть в каталоге, но недостаточно остатка у одного поставщика: "
            f"требуется {fmt_qty(requested_qty, unit)}, максимум в наличии - "
            f"{fmt_qty(best_stock.max_quantity, unit)} ({best_stock.offer_id}, "
            f"{best_stock.stock_packs} уп. × {fmt_qty(best_stock.pack_quantity, unit)})."
        )
        if matching_unit_analog:
            best_an = max(matching_unit_analog, key=lambda x: x.max_quantity)
            msg += (
                f" Разрешённый аналог ({best_an.offer_id}) также не покрывает объём "
                f"(доступно {fmt_qty(best_an.max_quantity, unit)})."
            )
        else:
            msg += " Замена на аналог в заявке не разрешена."
        return msg

    if matching_unit_analog:
        best_an = max(matching_unit_analog, key=lambda x: x.max_quantity)
        return (
            f"Точного товара в каталоге нет, а у разрешённого аналога ({best_an.offer_id}) "
            f"недостаточно остатка: требуется {fmt_qty(requested_qty, unit)}, "
            f"доступно {fmt_qty(best_an.max_quantity, unit)}."
        )

    if custom_reason:
        return f"Подходящего предложения в каталоге нет: {custom_reason}"
    return "В каталоге отсутствует товар с указанными характеристиками."
