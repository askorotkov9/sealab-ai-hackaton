"""Pydantic data models for AutoSnab procurement pipeline."""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


BaseUnit = Literal["kg", "l", "pcs"]
MatchStatus = Literal["exact", "analog", "no_match"]
NLUSource = Literal["fast_path", "llm", "offline_fallback"]


class CatalogItem(BaseModel):
    offer_id: str
    supplier_id: str
    category: str
    name: str
    base_unit: BaseUnit
    pack_quantity: float
    pack_price_rub: float
    stock_packs: int

    @property
    def max_quantity(self) -> float:
        return round(self.pack_quantity * self.stock_packs, 6)


class ParsedQuery(BaseModel):
    """Normalized NLU output consumed by the deterministic solver."""

    requested_quantity: Optional[float] = Field(
        default=None, description="Quantity converted to base unit (kg/l/pcs)."
    )
    unit: Optional[BaseUnit] = Field(
        default=None, description="Base unit of the request (kg/l/pcs)."
    )
    exact_offer_ids: list[str] = Field(default_factory=list)
    analog_offer_ids: list[str] = Field(default_factory=list)
    nlu_source: NLUSource = "fast_path"
    router_reasons: list[str] = Field(default_factory=list)
    no_match_reason: Optional[str] = None


class OfferEvaluation(BaseModel):
    offer_id: str
    supplier_id: str
    name: str
    category: str
    pack_quantity: float
    pack_price_rub: float
    stock_packs: int
    packs: int
    quantity: float
    unit: BaseUnit
    surplus: float
    total_rub: float
    match_level: Literal["exact", "analog"]
    nlu_source: Optional[NLUSource] = None


class ProcurementResult(BaseModel):
    """Full procurement decision. Submission fields match evaluate.py contract."""

    request_id: str
    status: MatchStatus
    offer_id: Optional[str] = None
    packs: Optional[int] = None
    quantity: Optional[float] = None
    unit: Optional[BaseUnit] = None
    total_rub: Optional[float] = None

    # Extended fields for UI & transparency (ignored by evaluate.py)
    request_text: str = ""
    requested_quantity: Optional[float] = None
    offer_name: Optional[str] = None
    supplier_id: Optional[str] = None
    pack_quantity: Optional[float] = None
    stock_packs: Optional[int] = None
    surplus: Optional[float] = None
    explanation: str = ""
    alternatives: list[OfferEvaluation] = Field(default_factory=list)
    nlu_source: NLUSource = "fast_path"
    router_reasons: list[str] = Field(default_factory=list)

    def to_submission_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "offer_id": self.offer_id,
            "packs": self.packs,
            "quantity": self.quantity,
            "unit": self.unit,
            "total_rub": self.total_rub,
        }


class SupplierTariff(BaseModel):
    supplier_id: str
    min_order_rub: float
    delivery_rub: float


class BasketSupplierSummary(BaseModel):
    supplier_id: str
    goods_rub: float
    min_order_rub: float
    delivery_rub: float
    subtotal_rub: float
    items: list[OfferEvaluation]


class BasketResult(BaseModel):
    feasible: bool
    goods_total_rub: Optional[float] = None
    delivery_total_rub: Optional[float] = None
    grand_total_rub: Optional[float] = None
    suppliers: list[BasketSupplierSummary] = Field(default_factory=list)
    nlu_sources: dict[str, int] = Field(default_factory=dict)
    explanation: str = ""
