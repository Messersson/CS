from __future__ import annotations

from dataclasses import dataclass


WEAR_LEVELS = [
    "Factory New",
    "Minimal Wear",
    "Field-Tested",
    "Well-Worn",
    "Battle-Scarred",
]

WEAR_PRICE_MULTIPLIERS = {
    "Factory New": 1.85,
    "Minimal Wear": 1.35,
    "Field-Tested": 1.0,
    "Well-Worn": 0.78,
    "Battle-Scarred": 0.62,
}


@dataclass(frozen=True)
class SkinTemplate:
    weapon: str
    finish: str
    base_price: float
    drift: float
    base_supply: float
    rarity: str
    wears: tuple[str, ...] = tuple(WEAR_LEVELS)

    @property
    def name(self) -> str:
        return f"{self.weapon} | {self.finish}"


SKIN_TEMPLATES = [
    SkinTemplate("AK-47", "Redline", 288.0, 0.00055, 7200, "Classified"),
    SkinTemplate("AK-47", "Asiimov", 760.0, 0.00058, 3400, "Covert"),
    SkinTemplate("AK-47", "Vulcan", 1220.0, 0.0005, 2500, "Covert"),
    SkinTemplate("AK-47", "Case Hardened", 1880.0, 0.00062, 1600, "Classified"),
    SkinTemplate("AWP", "Asiimov", 1338.0, 0.00072, 2100, "Covert"),
    SkinTemplate("AWP", "Dragon Lore", 62000.0, 0.00048, 90, "Covert"),
    SkinTemplate("AWP", "The Prince", 38000.0, 0.00046, 120, "Covert"),
    SkinTemplate("AWP", "Containment Breach", 1580.0, 0.0005, 1900, "Covert"),
    SkinTemplate("M4A1-S", "Printstream", 3065.0, 0.00038, 980, "Covert"),
    SkinTemplate("M4A1-S", "Hyper Beast", 510.0, 0.00042, 4300, "Covert"),
    SkinTemplate("M4A4", "Howl", 46000.0, 0.0005, 110, "Contraband"),
    SkinTemplate("M4A4", "The Emperor", 660.0, 0.00044, 3600, "Covert"),
    SkinTemplate("USP-S", "Kill Confirmed", 1063.0, 0.00044, 1750, "Covert"),
    SkinTemplate("USP-S", "Printstream", 980.0, 0.0004, 2400, "Covert"),
    SkinTemplate("Desert Eagle", "Printstream", 780.0, 0.00042, 3200, "Covert"),
    SkinTemplate("Desert Eagle", "Blaze", 6100.0, 0.00045, 780, "Restricted"),
    SkinTemplate("Glock-18", "Fade", 8800.0, 0.0005, 520, "Restricted"),
    SkinTemplate("Glock-18", "Water Elemental", 92.0, 0.00034, 9800, "Classified"),
    SkinTemplate("Butterfly Knife", "Doppler", 25998.0, 0.00062, 310, "Exceedingly Rare"),
    SkinTemplate("Karambit", "Doppler", 23800.0, 0.00057, 340, "Exceedingly Rare"),
    SkinTemplate("M9 Bayonet", "Marble Fade", 19800.0, 0.00054, 410, "Exceedingly Rare"),
    SkinTemplate("Sport Gloves", "Pandora's Box", 58000.0, 0.00049, 140, "Exceedingly Rare"),
    SkinTemplate("Specialist Gloves", "Fade", 16800.0, 0.00047, 460, "Exceedingly Rare"),
]


def make_item_id(template: SkinTemplate, wear: str) -> str:
    return f"{template.name} ({wear})"


def catalog_items() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for template in SKIN_TEMPLATES:
        for wear in template.wears:
            rows.append(
                {
                    "item_id": make_item_id(template, wear),
                    "weapon": template.weapon,
                    "finish": template.finish,
                    "wear": wear,
                    "rarity": template.rarity,
                    "base_price": round(template.base_price * WEAR_PRICE_MULTIPLIERS[wear], 2),
                }
            )
    return rows
