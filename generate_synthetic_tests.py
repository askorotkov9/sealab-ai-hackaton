"""Generate clean, rule-compliant synthetic adversarial tests for AutoSnab.

Reads catalog.json directly so expected answers are always 100% consistent with
the single-offer, indivisible-pack, stock-limited business rules.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog.json"

with open(CATALOG_PATH, encoding="utf-8") as f:
    CATALOG = json.load(f)

BY_ID = {x["offer_id"]: x for x in CATALOG}


def best_offer(offer_ids, qty, unit):
    cands = []
    for oid in offer_ids or []:
        item = BY_ID[oid]
        if item["base_unit"] != unit:
            continue
        packs = math.ceil(qty / item["pack_quantity"] - 1e-12)
        if packs <= item["stock_packs"]:
            total = packs * item["pack_price_rub"]
            fact_qty = round(packs * item["pack_quantity"], 6)
            cands.append((total, oid, packs, fact_qty, unit))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1]))
    return cands[0]


def make_answer(req_id, exact_ids, analog_ids, qty, unit):
    """Strictly follow rules: exact first; analog only if no exact covers stock; else no_match."""
    chosen = best_offer(exact_ids, qty, unit)
    if chosen:
        total, oid, packs, fqty, u = chosen
        return {
            "request_id": req_id,
            "status": "exact",
            "offer_id": oid,
            "packs": packs,
            "quantity": fqty,
            "unit": u,
            "total_rub": total,
        }
    chosen = best_offer(analog_ids, qty, unit)
    if chosen:
        total, oid, packs, fqty, u = chosen
        return {
            "request_id": req_id,
            "status": "analog",
            "offer_id": oid,
            "packs": packs,
            "quantity": fqty,
            "unit": u,
            "total_rub": total,
        }
    return {
        "request_id": req_id,
        "status": "no_match",
        "offer_id": None,
        "packs": None,
        "quantity": None,
        "unit": unit,
        "total_rub": None,
    }


# Format: (req_id, text, exact_ids, analog_ids, qty, unit, test_focus, expected_status_check)
SPECS = [
    # --- Core adversarial E01..E28 ---
    ("E01", "паст. 3,2% молока 8 л надо", ["P011", "P012"], [], 8.0, "l", "word_order_and_pack_pricing", "exact"),
    ("E02", "ультрапастериз. молока 3.2 10л плз", ["P013"], [], 10.0, "l", "abbreviation_and_merged_unit", "exact"),
    ("E03", "напиток овсяный 4 л", ["P015"], [], 4.0, "l", "direct_request_oat_drink", "exact"),
    ("E04", "полтора кило масла сливочного 82,5%", ["P021", "P022", "P023"], [], 1.5, "kg", "phrase_quantity_and_pack_opt", "exact"),
    ("E05", "масла сливочного 72.5% 21 кг дай", ["P024"], [], 21.0, "kg", "stock_overflow_exact_boundary", "no_match"),
    ("E06", "масло сливочное 82.5 6 кг, если вдруг нет то спред возьмем", ["P021", "P022", "P023"], ["P025"], 6.0, "kg", "conditional_substitution_not_needed", "exact"),
    ("E07", "масло сливочное 82.5 14 кг, если не хватит — можно спред", ["P021", "P022", "P023"], ["P025"], 14.0, "kg", "conditional_substitution_triggered", "analog"),
    ("E08", "в/с пшен муки 71 кг напечь", ["P031", "P032", "P033"], [], 71.0, "kg", "pack_opt_over_stock_limit", "exact"),
    ("E09", "ржаной муки 80 кг", ["P035"], [], 80.0, "kg", "stock_overflow_rye", "no_match"),
    ("E10", "муки пшеничной 1-го сорта 33 кг", ["P034"], [], 33.0, "kg", "ordinal_grade_variant", "exact"),
    ("E11", "с1 яиц куриных 120 штук", ["P041", "P042", "P043"], [], 120.0, "pcs", "word_order_and_tray_vs_box", "exact"),
    ("E12", "яиц куриных c0 405 шт", ["P044"], [], 405.0, "pcs", "stock_overflow_c0", "no_match"),
    ("E13", "перепелиных яиц 100 шт", ["P045"], [], 100.0, "pcs", "inflected_species_form", "exact"),
    ("E14", "сливовидных помидоров свежих 12 кг", ["P051", "P052"], [], 12.0, "kg", "synonym_and_pack_pricing", "exact"),
    ("E15", "томатов черри свежих 10,25 кг", ["P054"], [], 10.25, "kg", "stock_overflow_cherry", "no_match"),
    ("E16", "томатов резаных консервированных 38 кг", ["P055"], [], 38.0, "kg", "stock_overflow_canned", "no_match"),
    ("E17", "круглых томатов свежих 50 кг", ["P053"], [], 50.0, "kg", "exact_full_stock_round_tomatoes", "exact"),
    ("E18", "охл кур грудки 19 кг, только филе грудки!", ["P061", "P062"], [], 19.0, "kg", "strict_cut_constraint_and_stock", "exact"),
    ("E19", "филе куриной грудки охл 37 кг, заморозку допускаю", ["P061", "P062"], ["P063"], 37.0, "kg", "chilled_stock_shortage_triggers_frozen", "analog"),
    ("E20", "филе бедра куриного охл 25 кг", ["P064"], [], 25.0, "kg", "thigh_stock_overflow", "no_match"),
    ("E21", "филе индейки охл 21 кг", ["P065"], [], 21.0, "kg", "turkey_stock_overflow", "no_match"),
    ("E22", "сливок питьевых 33% 2,5 л", ["P071", "P072", "P073"], [], 2.5, "l", "decimal_comma_and_half_liter_packs", "exact"),
    ("E23", "сливок молочных 20% 31 л", ["P074"], [], 31.0, "l", "stock_overflow_cream_20", "no_match"),
    ("E24", "сливок растительных для взбивания 20 л", ["P075"], [], 20.0, "l", "direct_request_for_plant_cream", "exact"),
    ("E25", "моцареллы в рассоле 3750 гр", ["P083"], [], 3.75, "kg", "grams_to_kg_exact_max_stock", "exact"),
    ("E26", "моцарелла для пиццы 17 кг", ["P081", "P082"], [], 17.0, "kg", "stock_overflow_mozzarella", "no_match"),
    ("E27", "сыр сулугуни 15 кг", ["P084"], [], 15.0, "kg", "exact_max_stock_suluguni", "exact"),
    ("E28", "подсолнечного нераф масла 51 л", ["P094"], [], 51.0, "l", "stock_overflow_unrefined_oil", "no_match"),
    ("E29", "оливкового масла 20 л", ["P095"], [], 20.0, "l", "exact_full_stock_olive_oil", "exact"),
    ("E30", "пропаренного риса 50 кг", ["P105"], [], 50.0, "kg", "exact_max_stock_parboiled_rice", "exact"),

    # --- Milk (10) ---
    ("N001", "молока пастериз 3,2 17л на завтра", ["P011", "P012"], [], 17.0, "l", "abbreviation_and_merged_unit", "exact"),
    ("N002", "молоко 3.2 паст 30л ровно", ["P011", "P012"], [], 30.0, "l", "exact_max_stock_p012_30l", "exact"),
    ("N003", "молоко 3.2 паст 31л плз", ["P011", "P012"], [], 31.0, "l", "plus1_over_max_single_offer_30l", "no_match"),
    ("N004", "увт молока 3,2 40 литров", ["P013"], [], 40.0, "l", "uht_exact_stock", "exact"),
    ("N005", "ультрапаст молоко 3.2% 41 л", ["P013"], [], 41.0, "l", "uht_plus1_over_stock", "no_match"),
    ("N006", "2,5% пастеризованное коровье молко 1500 мл", ["P014"], [], 1.5, "l", "ml_to_l_and_typo", "exact"),
    ("N007", "молоко 2.5 паст 31 л", ["P014"], [], 31.0, "l", "milk_25_over_stock", "no_match"),
    ("N008", "молоко коровье 3.2 паст 35 л, если нет — ультрапастеризованное", ["P011", "P012"], ["P013"], 35.0, "l", "analog_uht_when_past_short", "analog"),
    ("N009", "молоко коровье 3.2 паст 28 л, если нет — овсяный напиток", ["P011", "P012"], ["P015"], 28.0, "l", "exact_covers_28l_analog_not_used", "exact"),
    ("N010", "безлактозное молоко 3,2% 5 л", [], [], 5.0, "l", "missing_attribute_lactose_free", "no_match"),

    # --- Butter & Spread (10) ---
    ("N011", "масло сливочное 82.5% 7,2 кг", ["P021", "P022", "P023"], [], 7.2, "kg", "pack_opt_7_2kg", "exact"),
    ("N012", "масло слив 82,5 7.3 кг надо", ["P021", "P022", "P023"], [], 7.3, "kg", "fractional_over_40x018", "exact"),
    ("N013", "масла сливочного 82,5% 12 кг", ["P021", "P022", "P023"], [], 12.0, "kg", "exact_12x1kg_max_p022", "exact"),
    ("N014", "масло сливочное 82.5% 13 кг", ["P021", "P022", "P023"], [], 13.0, "kg", "over_max_single_offer_butter_825", "no_match"),
    ("N015", "полкило масла сливочного 72,5% возьмем", ["P024"], [], 0.5, "kg", "polkilo_butter_725", "exact"),
    ("N016", "масло сливочное 72.5 20 кг", ["P024"], [], 20.0, "kg", "exact_max_stock_725", "exact"),
    ("N017", "спред растительно-сливочный 20 кг", ["P025"], [], 20.0, "kg", "direct_spread_exact_stock", "exact"),
    ("N018", "спред 21 кг", ["P025"], [], 21.0, "kg", "spread_over_stock", "no_match"),
    ("N019", "масло сливочное 82,5 1 кг, но без спреда!", ["P021", "P022", "P023"], [], 1.0, "kg", "negation_no_spread", "exact"),
    ("N020", "масло сливочное 80% 2 кг", [], [], 2.0, "kg", "nonexistent_fat_80", "no_match"),

    # --- Flour (10) ---
    ("N021", "муки пшеничной в/с 70 кг", ["P031", "P032", "P033"], [], 70.0, "kg", "exact_7x10kg_vs_3x25kg", "exact"),
    ("N022", "пшеничной муки высшего сорта 100 кг", ["P031", "P032", "P033"], [], 100.0, "kg", "exact_4x25kg_max_stock", "exact"),
    ("N023", "мука пшеничная в/с 101 кг", ["P031", "P032", "P033"], [], 101.0, "kg", "over_all_flour_top_stock", "no_match"),
    ("N024", "мука пшеничная 1 сорт 99,5 кг", ["P034"], [], 99.5, "kg", "exact_20x5kg_100kg", "exact"),
    ("N025", "муки пшеничной первого сорта 100,1 кг", ["P034"], [], 100.1, "kg", "just_over_100kg_first_grade", "no_match"),
    ("N026", "ржаная мука 75 кг", ["P035"], [], 75.0, "kg", "exact_max_rye_flour", "exact"),
    ("N027", "мука ржаная 76 кг", ["P035"], [], 76.0, "kg", "over_max_rye_flour", "no_match"),
    ("N028", "мука цельнозерновая 10 кг", [], [], 10.0, "kg", "missing_wholegrain_flour", "no_match"),
    ("N029", "пшеничной в/с муки 500 гр", ["P031", "P032", "P033"], [], 0.5, "kg", "small_grams_flour", "exact"),
    ("N030", "муки пшен в/с 26 кг", ["P031", "P032", "P033"], [], 26.0, "kg", "pack_comparison_26kg", "exact"),

    # --- Eggs (10) ---
    ("N031", "яйцо куриное с1 300 шт", ["P041", "P042", "P043"], [], 300.0, "pcs", "exact_300_pcs_opt", "exact"),
    ("N032", "яиц куриных с1 360 штук", ["P041", "P042", "P043"], [], 360.0, "pcs", "exact_360_pcs_opt", "exact"),
    ("N033", "яйцо куриное с1 400 шт", ["P041", "P042", "P043"], [], 400.0, "pcs", "exact_400_pcs_max_p041", "exact"),
    ("N034", "яиц куриных c1 401 шт", ["P041", "P042", "P043"], [], 401.0, "pcs", "over_all_c1_stock", "no_match"),
    ("N035", "яйцо куриное с0 15 шт", ["P044"], [], 15.0, "pcs", "c0_ceil_to_20", "exact"),
    ("N036", "перепелиные яйца 600 шт", ["P045"], [], 600.0, "pcs", "exact_max_quail_eggs", "exact"),
    ("N037", "яйца перепелиные 601 шт", ["P045"], [], 601.0, "pcs", "over_max_quail_eggs", "no_match"),
    ("N038", "яйцо куриное с2 20 шт", [], [], 20.0, "pcs", "missing_c2_eggs", "no_match"),
    ("N039", "десяток куриных яиц с1", ["P041", "P042", "P043"], [], 10.0, "pcs", "phrase_quantity_desyatok", "exact"),
    ("N040", "яиц кур c1 91 шт", ["P041", "P042", "P043"], [], 91.0, "pcs", "just_over_90_box", "exact"),

    # --- Tomatoes (10) ---
    ("N041", "томаты сливка свежие 20 кг", ["P051", "P052"], [], 20.0, "kg", "exact_20kg_plum_tomatoes", "exact"),
    ("N042", "помидоры сливка свежие 30 кг", ["P051", "P052"], [], 30.0, "kg", "exact_max_single_offer_30kg_plum", "exact"),
    ("N043", "томатов сливка свежих 31 кг", ["P051", "P052"], [], 31.0, "kg", "over_max_single_offer_30kg_plum", "no_match"),
    ("N044", "томаты сливка свежие 32 кг, если не хватит можно круглые", ["P051", "P052"], ["P053"], 32.0, "kg", "analog_round_tomatoes_32kg", "analog"),
    ("N045", "помидоры круглые свежие 51 кг", ["P053"], [], 51.0, "kg", "over_max_round_tomatoes", "no_match"),
    ("N046", "черри томаты свежие 10 кг", ["P054"], [], 10.0, "kg", "exact_max_cherry_10kg", "exact"),
    ("N047", "черри помидоры свежие 500 гр", ["P054"], [], 0.5, "kg", "cherry_500g_to_2packs", "exact"),
    ("N048", "томаты резаные конс. 37,5 кг", ["P055"], [], 37.5, "kg", "exact_max_canned_37_5kg", "exact"),
    ("N049", "томаты целые консервированные 5 кг", [], [], 5.0, "kg", "whole_canned_not_in_catalog", "no_match"),
    ("N050", "свежих томатов сливка 6 кг", ["P051", "P052"], [], 6.0, "kg", "word_order_6kg_plum", "exact"),

    # --- Chicken & Poultry (10) ---
    ("N051", "филе грудки куриное охл 20 кг", ["P061", "P062"], [], 20.0, "kg", "exact_max_single_offer_20kg_chilled_breast", "exact"),
    ("N052", "филе куриной грудки охл 21 кг", ["P061", "P062"], [], 21.0, "kg", "just_over_20kg_single_offer_no_sub", "no_match"),
    ("N053", "грудка куриная филе заморож 50 кг", ["P063"], [], 50.0, "kg", "exact_max_50kg_frozen_breast", "exact"),
    ("N054", "филе грудки куриное заморож. 51 кг", ["P063"], [], 51.0, "kg", "over_max_50kg_frozen_breast", "no_match"),
    ("N055", "филе бедра куриное охл 24 кг", ["P064"], [], 24.0, "kg", "exact_max_24kg_thigh_fillet", "exact"),
    ("N056", "филе грудки куриной охл 22 кг, можно бедро", ["P061", "P062"], ["P064"], 22.0, "kg", "analog_thigh_22kg_when_breast_short", "analog"),
    ("N057", "филе индейки охл 20 кг", ["P065"], [], 20.0, "kg", "exact_max_20kg_turkey_fillet", "exact"),
    ("N058", "крылья куриные охл 10 кг", [], [], 10.0, "kg", "missing_chicken_wings", "no_match"),
    ("N059", "охлажденное филе куриной грудки 2 кг", ["P061", "P062"], [], 2.0, "kg", "exact_1pack_p061", "exact"),
    ("N060", "филе грудки кур охл 10 кг", ["P061", "P062"], [], 10.0, "kg", "exact_10kg_pack_opt", "exact"),

    # --- Cream (10) ---
    ("N061", "сливки молочные 33% 18 л", ["P071", "P072", "P073"], [], 18.0, "l", "exact_max_single_offer_18l_dairy_33", "exact"),
    ("N062", "сливки питьевые 33% 19 л", ["P071", "P072", "P073"], [], 19.0, "l", "just_over_18l_single_offer", "no_match"),
    ("N063", "сливок молочных 33% 1500 мл", ["P071", "P072", "P073"], [], 1.5, "l", "cream_33_1500ml_opt", "exact"),
    ("N064", "сливки молочные 20% 30 л", ["P074"], [], 30.0, "l", "exact_max_30l_cream_20", "exact"),
    ("N065", "сливки растительные для взбивания 21 л", ["P075"], [], 21.0, "l", "over_max_20l_plant_cream", "no_match"),
    ("N066", "сливки молочные 33% 19 л, если не хватит — можно растительные", ["P071", "P072", "P073"], ["P075"], 19.0, "l", "analog_plant_cream_19l_on_shortage", "analog"),
    ("N067", "сливки молочные 10% 5 л", [], [], 5.0, "l", "missing_10pct_cream", "no_match"),
    ("N068", "питьевые сливки 33% 6 л", ["P071", "P072", "P073"], [], 6.0, "l", "exact_6l_cream_33", "exact"),
    ("N069", "сливки молочные 20% 500 мл", ["P074"], [], 0.5, "l", "cream_20_500ml_ceil_1l", "exact"),
    ("N070", "растительные сливки 1 л", ["P075"], [], 1.0, "l", "exact_1l_plant_cream", "exact"),

    # --- Cheese (10) ---
    ("N071", "моцарелла для пиццы 12 кг", ["P081", "P082"], [], 12.0, "kg", "exact_12kg_mozzarella_pizza", "exact"),
    ("N072", "моцарелла пицца блок 16 кг", ["P081", "P082"], [], 16.0, "kg", "exact_16kg_block_p082", "exact"),
    ("N073", "моцарелла для пиццы 18 кг", ["P081", "P082"], [], 18.0, "kg", "over_max_16kg_mozzarella_pizza", "no_match"),
    ("N074", "моцарелла в рассоле 3,75 кг", ["P083"], [], 3.75, "kg", "exact_max_3_75kg_brine", "exact"),
    ("N075", "моцарелла в рассоле 3.8 кг", ["P083"], [], 3.8, "kg", "just_over_3_75kg_brine", "no_match"),
    ("N076", "сыр сулугуни 16 кг", ["P084"], [], 16.0, "kg", "over_max_15kg_suluguni", "no_match"),
    ("N077", "сырный продукт для пиццы 30 кг", ["P085"], [], 30.0, "kg", "exact_max_30kg_cheese_product", "exact"),
    ("N078", "сырный продукт 31 кг", ["P085"], [], 31.0, "kg", "over_max_30kg_cheese_product", "no_match"),
    ("N079", "моцарелла для пиццы 17 кг, если нет можно сырный продукт", ["P081", "P082"], ["P085"], 17.0, "kg", "analog_cheese_product_on_shortage", "analog"),
    ("N080", "сыр пармезан 3 кг", [], [], 3.0, "kg", "missing_parmesan", "no_match"),

    # --- Vegetable Oil (10) ---
    ("N081", "масло подсолнечное раф 45 л", ["P091", "P092", "P093"], [], 45.0, "l", "exact_max_single_offer_45l_refined_sunflower", "exact"),
    ("N082", "подсолнечное рафинированное масло 46 л", ["P091", "P092", "P093"], [], 46.0, "l", "over_max_single_offer_45l_refined", "no_match"),
    ("N083", "масло подсолн. раф. 15 л", ["P091", "P092", "P093"], [], 15.0, "l", "exact_15l_box_vs_3x5l", "exact"),
    ("N084", "нерафинированное подсолнечное масло 50 л", ["P094"], [], 50.0, "l", "exact_max_50l_unrefined", "exact"),
    ("N085", "подсолнечное масло нераф 5 л", ["P094"], [], 5.0, "l", "exact_1pack_unrefined", "exact"),
    ("N086", "оливковое масло 21 л", ["P095"], [], 21.0, "l", "over_max_20l_olive_oil", "no_match"),
    ("N087", "оливковое масло 250 мл", ["P095"], [], 0.25, "l", "olive_oil_250ml_ceil_1l", "exact"),
    ("N088", "кукурузное масло 10 л", [], [], 10.0, "l", "missing_corn_oil", "no_match"),
    ("N089", "подсолнечное раф масло 48 л, если не хватит — нераф", ["P091", "P092", "P093"], ["P094"], 48.0, "l", "analog_unrefined_48l_on_shortage", "analog"),
    ("N090", "масло подсолнечное раф 40 л", ["P091", "P092", "P093"], [], 40.0, "l", "exact_40l_refined_opt", "exact"),

    # --- Rice (10) ---
    ("N091", "рис круглозерный 50 кг", ["P101", "P102", "P103"], [], 50.0, "kg", "exact_max_single_offer_50kg_round_rice", "exact"),
    ("N092", "круглозерный рис 51 кг", ["P101", "P102", "P103"], [], 51.0, "kg", "over_max_single_offer_50kg_round_rice", "no_match"),
    ("N093", "рис круглозерный 25 кг", ["P101", "P102", "P103"], [], 25.0, "kg", "exact_25kg_1x25_vs_5x5", "exact"),
    ("N094", "длиннозерный рис 50 кг", ["P104"], [], 50.0, "kg", "exact_max_50kg_long_rice", "exact"),
    ("N095", "рис длиннозерный 50,5 кг", ["P104"], [], 50.5, "kg", "just_over_50kg_long_rice", "no_match"),
    ("N096", "пропаренный рис 50 кг", ["P105"], [], 50.0, "kg", "exact_max_50kg_parboiled_rice", "exact"),
    ("N097", "рис пропаренный 51 кг", ["P105"], [], 51.0, "kg", "over_max_50kg_parboiled_rice", "no_match"),
    ("N098", "рис басмати 10 кг", [], [], 10.0, "kg", "missing_basmati_rice", "no_match"),
    ("N099", "круглозерного риса 500 гр", ["P101", "P102", "P103"], [], 0.5, "kg", "rice_500g_ceil_1kg", "exact"),
    ("N100", "пропаренного риса 52 кг, если нет — длиннозерный", ["P105"], ["P104"], 52.0, "kg", "analog_long_rice_also_short_no_match", "no_match"),

    # --- Extra edge cases: incompatible units & compound substitution constraints (N101..N106) ---
    ("N101", "молоко пастеризованное 3,2% 5 кг", [], [], 5.0, "kg", "incompatible_unit_kg_for_milk", "no_match"),
    ("N102", "яйцо куриное С1 2 кг", [], [], 2.0, "kg", "incompatible_unit_kg_for_eggs", "no_match"),
    ("N103", "масло сливочное 82,5% 2 л", [], [], 2.0, "l", "incompatible_unit_l_for_butter", "no_match"),
    ("N104", "филе грудки куриное охл 25 кг, можно замороженное, но строго грудку", ["P061", "P062"], ["P063"], 25.0, "kg", "compound_substitution_constraint", "analog"),
    ("N105", "молоко пастеризованное 3,2% 35 л, можно 2,5%, но только пастеризованное", ["P011", "P012"], ["P014"], 35.0, "l", "compound_sub_analog_also_short", "no_match"),
    ("N106", "молоко пастеризованное 3,2% 25 л, можно 2,5% если не хватит", ["P011", "P012"], ["P014"], 25.0, "l", "exact_p012_covers_25l_no_sub_needed", "exact"),
]


def main():
    requests_out = []
    answers_out = []
    for req_id, text, ex_ids, an_ids, qty, unit, tag, exp_status in SPECS:
        ans = make_answer(req_id, ex_ids, an_ids, qty, unit)
        assert ans["status"] == exp_status, (
            f"Spec mismatch for {req_id}: expected {exp_status}, got {ans['status']} ({ans})"
        )
        requests_out.append({"request_id": req_id, "text": text, "test_focus": tag})
        answers_out.append(ans)

    dataset = {
        "meta": {
            "description": f"{len(requests_out)} verified adversarial & edge-case requests against catalog.json",
            "total_requests": len(requests_out),
            "statuses_breakdown": {
                "exact": sum(1 for a in answers_out if a["status"] == "exact"),
                "analog": sum(1 for a in answers_out if a["status"] == "analog"),
                "no_match": sum(1 for a in answers_out if a["status"] == "no_match"),
            },
        },
        "requests": requests_out,
        "expected_answers": answers_out,
    }

    (ROOT / "synthetic_tests.json").write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tests_dir = ROOT / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "synthetic_requests.json").write_text(
        json.dumps(
            [{"request_id": r["request_id"], "text": r["text"]} for r in requests_out],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (tests_dir / "synthetic_expected.json").write_text(
        json.dumps(answers_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Generated:", json.dumps(dataset["meta"], ensure_ascii=False))


if __name__ == "__main__":
    main()
