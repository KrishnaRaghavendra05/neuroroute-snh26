"""Build the bundled trusted-reference collections from authoritative downloads (run offline, once).

    py scripts/build_reference_data.py --pubchem periodictable.json --nist-b8 b8.html --nist-b9 b9.html \
        --nist-footnotes footnotes.html --retrieved 2026-12-06

Inputs (downloaded separately; never fetched by this script or by NeuroRoute at run time):
  --pubchem         https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/JSON
  --nist-b8         NIST SP 811 Appendix B.8 (factors for units listed alphabetically)
  --nist-b9         NIST SP 811 Appendix B.9 (factors by kind of quantity; temperature formulas)
  --nist-footnotes  NIST SP 811 footnotes (exact factor for the avoirdupois pound; nautical mile)

Outputs: data/references/elements.json and data/references/units.json. Every value is parsed from the
inputs; nothing is typed in by hand except the SI prefixes (exact by definition of the SI) and the list of
which source rows to take. The build fails if a required row or statement is missing or changes form.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "references"

PUBCHEM_PAGE = "https://pubchem.ncbi.nlm.nih.gov/periodic-table/"
PUBCHEM_DATA = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/JSON"
SP811_B8 = "https://www.nist.gov/pml/special-publication-811/nist-guide-si-appendix-b-conversion-factors/nist-guide-si-appendix-b8"
SP811_B9 = "https://www.nist.gov/pml/special-publication-811/nist-guide-si-appendix-b-conversion-factors/nist-guide-si-appendix-b9"
SP811_FOOT = "https://www.nist.gov/pml/special-publication-811/nist-guide-si-footnotes"
SI_BROCHURE = "https://www.bipm.org/en/publications/si-brochure"


def _clean(x: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", x))).replace("\xa0", " ").strip()


def _text(raw: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw))).replace("\xa0", " ")


def build_elements(pubchem: Path, retrieved: str) -> dict:
    table = json.loads(pubchem.read_text(encoding="utf-8"))["Table"]
    cols = table["Columns"]["Column"]
    i_num, i_sym, i_name = cols.index("AtomicNumber"), cols.index("Symbol"), cols.index("Name")
    elements = []
    for row in table["Row"]:
        c = row["Cell"]
        num, sym, name = int(c[i_num]), c[i_sym].strip(), c[i_name].strip()
        if not (re.fullmatch(r"[A-Z][a-z]{0,2}", sym) and re.fullmatch(r"[A-Za-z]+", name)):
            raise SystemExit(f"unexpected element row: {c[:3]}")
        elements.append({"number": num, "symbol": sym, "name": name})
    nums = [e["number"] for e in elements]
    if nums != list(range(1, len(nums) + 1)) or len(nums) != 118:
        raise SystemExit(f"expected atomic numbers 1..118 without gaps, got {len(nums)} rows")
    if len({e["symbol"] for e in elements}) != 118 or len({e["name"].lower() for e in elements}) != 118:
        raise SystemExit("element symbols and names must be unique")
    return {
        "collection": "elements",
        "description": "All 118 chemical elements: atomic number, symbol and name (complete collection).",
        "source": {"name": "PubChem Periodic Table, National Center for Biotechnology Information (NIH)",
                   "url": PUBCHEM_PAGE, "data_url": PUBCHEM_DATA, "retrieved": retrieved,
                   "fields_used": ["AtomicNumber", "Symbol", "Name"],
                   "reuse": "NCBI places no restrictions on the use or distribution of PubChem data; element "
                            "numbers, symbols and names are factual data standardised by IUPAC. Names use "
                            "PubChem's (U.S.) spellings."},
        "elements": elements,
    }


# Which NIST SP 811 B.8 rows to take: (unit id, row label prefix, row target unit prefix).
B8_ROWS = [
    ("inch", "inch (in)", "meter (m)"), ("foot", "foot (ft)", "meter (m)"), ("yard", "yard (yd)", "meter (m)"),
    ("mile", "mile (mi)", "meter (m)"), ("liter", "liter (L)", "cubic meter"),
    ("ounce", "ounce (avoirdupois) (oz)", "kilogram (kg)"), ("short_ton", "ton, short (2000 lb)", "kilogram (kg)"),
    ("tonne", "tonne (called \"metric ton\" in U.S.) (t)", "kilogram (kg)"),
    ("us_gallon", "gallon (U.S.) (gal)", "cubic meter"), ("us_quart", "quart (U.S. liquid) (liq qt)", "cubic meter"),
    ("us_pint", "pint (U.S. liquid) (liq pt)", "cubic meter"), ("us_cup", "cup (U.S.)", "cubic meter"),
    ("us_fluid_ounce", "ounce (U.S. fluid) (fl oz)", "cubic meter"), ("minute", "minute (min)", "second (s)"),
    ("hour", "hour (h)", "second (s)"), ("day", "day (d)", "second (s)"), ("hectare", "hectare (ha)", "square meter"),
    ("mile_per_hour", "mile per hour (mi/h)", "kilometer per hour"),
]

# Names people write, per unit (matching vocabulary, not values).
NAMES = {
    "meter": (["meter", "meters", "metre", "metres"], ["m"]),
    "kilometer": (["kilometer", "kilometers", "kilometre", "kilometres"], ["km"]),
    "centimeter": (["centimeter", "centimeters", "centimetre", "centimetres"], ["cm"]),
    "millimeter": (["millimeter", "millimeters", "millimetre", "millimetres"], ["mm"]),
    "inch": (["inch", "inches"], ["in"]), "foot": (["foot", "feet"], ["ft"]), "yard": (["yard", "yards"], ["yd"]),
    "mile": (["mile", "miles"], ["mi"]), "nautical_mile": (["nautical mile", "nautical miles"], ["nmi"]),
    "kilogram": (["kilogram", "kilograms", "kilo", "kilos"], ["kg"]), "gram": (["gram", "grams"], ["g"]),
    "milligram": (["milligram", "milligrams"], ["mg"]), "pound": (["pound", "pounds"], ["lb", "lbs"]),
    "ounce": (["ounce", "ounces"], ["oz"]), "short_ton": (["short ton", "short tons"], []),
    "tonne": (["tonne", "tonnes", "metric ton", "metric tons"], ["t"]),
    "liter": (["liter", "liters", "litre", "litres"], ["L", "l"]),
    "milliliter": (["milliliter", "milliliters", "millilitre", "millilitres"], ["mL", "ml"]),
    "cubic_meter": (["cubic meter", "cubic meters", "cubic metre", "cubic metres"], ["m3", "m³"]),
    "us_gallon": (["gallon", "gallons", "us gallon", "us gallons", "u.s. gallon", "u.s. gallons"], ["gal"]),
    "us_quart": (["quart", "quarts"], ["qt"]), "us_pint": (["pint", "pints"], ["pt"]),
    "us_cup": (["cup", "cups"], []), "us_fluid_ounce": (["fluid ounce", "fluid ounces"], ["fl oz"]),
    "second": (["second", "seconds"], ["s", "sec"]), "minute": (["minute", "minutes"], ["min"]),
    "hour": (["hour", "hours"], ["h", "hr", "hrs"]), "day": (["day", "days"], []),
    "square_meter": (["square meter", "square meters", "square metre", "square metres"], ["m2", "m²"]),
    "hectare": (["hectare", "hectares"], ["ha"]),
    "kilometer_per_hour": (["kilometer per hour", "kilometers per hour", "kilometre per hour",
                            "kilometres per hour"], ["km/h", "kph"]),
    "mile_per_hour": (["mile per hour", "miles per hour"], ["mph", "mi/h"]),
    "meter_per_second": (["meter per second", "meters per second", "metre per second", "metres per second"], ["m/s"]),
    "celsius": (["degree celsius", "degrees celsius", "celsius", "centigrade"], ["°C", "ºC", "C"]),
    "fahrenheit": (["degree fahrenheit", "degrees fahrenheit", "fahrenheit"], ["°F", "ºF", "F"]),
    "kelvin": (["kelvin", "kelvins"], ["K"]),
}
DIMENSION = {**{u: "length" for u in ("meter", "kilometer", "centimeter", "millimeter", "inch", "foot", "yard", "mile",
                                       "nautical_mile")},
             **{u: "mass" for u in ("kilogram", "gram", "milligram", "pound", "ounce", "short_ton", "tonne")},
             **{u: "volume" for u in ("liter", "milliliter", "cubic_meter", "us_gallon", "us_quart", "us_pint",
                                      "us_cup", "us_fluid_ounce")},
             **{u: "time" for u in ("second", "minute", "hour", "day")},
             **{u: "area" for u in ("square_meter", "hectare")},
             **{u: "speed" for u in ("kilometer_per_hour", "mile_per_hour", "meter_per_second")},
             **{u: "temperature" for u in ("celsius", "fahrenheit", "kelvin")}}
DISPLAY = {"us_gallon": "U.S. gallon", "us_quart": "U.S. liquid quart", "us_pint": "U.S. liquid pint",
           "us_cup": "U.S. cup", "us_fluid_ounce": "U.S. fluid ounce", "short_ton": "short ton",
           "nautical_mile": "nautical mile", "cubic_meter": "cubic meter", "square_meter": "square meter",
           "kilometer_per_hour": "kilometer per hour", "mile_per_hour": "mile per hour",
           "meter_per_second": "meter per second", "celsius": "degree Celsius", "fahrenheit": "degree Fahrenheit"}
# Bare customary volume names are read as U.S. units: an assumption the answer states (never a direct answer).
ASSUMED = {"us_gallon": "gallon read as the U.S. gallon", "us_quart": "quart read as the U.S. liquid quart",
           "us_pint": "pint read as the U.S. liquid pint", "us_cup": "cup read as the U.S. cup",
           "us_fluid_ounce": "fluid ounce read as the U.S. fluid ounce"}


def _b8_rows(raw: str) -> dict[str, tuple[str, bool]]:
    out = {}
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", raw, re.S):
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)
        if len(cells) < 4:
            continue
        frm, to = _clean(cells[0]), _clean(cells[1])
        mant, exp = _clean(cells[2]).replace(" ", ""), _clean(cells[3]).replace(" ", "")
        bold = all(("<b>" in c or "<strong>" in c) for c in cells[2:4])
        for uid, label, target in B8_ROWS:
            if frm.startswith(label) and to.startswith(target) and uid not in out:
                if not re.fullmatch(r"\d\.\d*", mant) or not re.fullmatch(r"E[+-]\d\d", exp):
                    raise SystemExit(f"unexpected factor format for {uid}: {mant} {exp}")
                out[uid] = (f"{mant}E{exp[1:]}", bold)
    missing = [u for u, _, _ in B8_ROWS if u not in out]
    if missing:
        raise SystemExit(f"NIST SP 811 B.8 rows not found: {missing}")
    return out


def build_units(b8: Path, b9: Path, foot: Path, retrieved: str) -> dict:
    rows = _b8_rows(b8.read_text(encoding="utf-8", errors="replace"))
    ftext = _text(foot.read_text(encoding="utf-8", errors="replace"))
    m = re.search(r"exact conversion factor is (4\.535 923 7 E-01)\. All units in Secs\. B\.8 and B\.9 that contain "
                  r"the pound refer to the avoirdupois pound", ftext)
    if not m:
        raise SystemExit("SP 811 footnote with the exact avoirdupois pound factor not found")
    pound = m.group(1).replace(" ", "").replace("E", "E")
    if not re.search(r"1 nautical mile = 1852 m", ftext.replace(" ", " ").replace("  ", " ")):
        raise SystemExit("SP 811 footnote defining the nautical mile not found")
    t9 = _text(b9.read_text(encoding="utf-8", errors="replace"))
    for formula in (r"T /K = t /°C \+ 273\.15", r"t /°C = \( t /°F - 32 \)/ 1\.8"):
        if not re.search(formula, t9):
            raise SystemExit(f"SP 811 B.9 temperature formula not found: {formula}")

    def si(uid, factor, base, exact, src, note=""):
        return {"id": uid, "dimension": DIMENSION[uid], "names": NAMES[uid][0], "symbols": NAMES[uid][1],
                "display": DISPLAY.get(uid, uid.replace("_", " ")), "to_base": factor, "base": base,
                "exact": exact, "source": src, **({"note": note} if note else {}),
                **({"assumption_if_bare": ASSUMED[uid]} if uid in ASSUMED else {})}

    sp = f"NIST SP 811 Appendix B.8 ({SP811_B8})"
    pre = f"SI prefix, exact by definition ({SI_BROCHURE})"
    units = [
        si("meter", "1", "meter", True, "SI base unit"),
        si("kilometer", "1000", "meter", True, pre), si("centimeter", "0.01", "meter", True, pre),
        si("millimeter", "0.001", "meter", True, pre),
        si("nautical_mile", "1852", "meter", True, f"NIST SP 811 footnotes ({SP811_FOOT})"),
        si("kilogram", "1", "kilogram", True, "SI base unit"), si("gram", "0.001", "kilogram", True, pre),
        si("milligram", "0.000001", "kilogram", True, pre),
        si("pound", pound, "kilogram", True, f"NIST SP 811 footnote 22, exact ({SP811_FOOT})"),
        si("cubic_meter", "1", "cubic_meter", True, "SI derived unit"),
        si("milliliter", "0.000001", "cubic_meter", True, f"{pre}; liter = 0.001 m³"),
        si("second", "1", "second", True, "SI base unit"),
        si("square_meter", "1", "square_meter", True, "SI derived unit"),
        si("meter_per_second", "1", "meter_per_second", True, "SI derived unit"),
        si("kilometer_per_hour", "1000/3600", "meter_per_second", True, f"{pre}; hour = 3600 s"),
    ]
    base_of = {"inch": "meter", "foot": "meter", "yard": "meter", "mile": "meter", "liter": "cubic_meter",
               "ounce": "kilogram", "short_ton": "kilogram", "tonne": "kilogram", "us_gallon": "cubic_meter",
               "us_quart": "cubic_meter", "us_pint": "cubic_meter", "us_cup": "cubic_meter",
               "us_fluid_ounce": "cubic_meter", "minute": "second", "hour": "second", "day": "second",
               "hectare": "square_meter", "mile_per_hour": "kilometer_per_hour"}
    for uid, (factor, exact) in rows.items():
        units.append(si(uid, factor, base_of[uid], exact,
                        f"{sp}, {'exact (boldface)' if exact else 'rounded to 7 significant digits'}"))
    # mile per hour is listed against km/h: restate it against m/s with exact arithmetic
    mph = next(u for u in units if u["id"] == "mile_per_hour")
    mph["to_base"] = str(Fraction(mph["to_base"].replace("E+00", "")) * Fraction(1000, 3600))
    mph["base"] = "meter_per_second"
    units += [
        {"id": "celsius", "dimension": "temperature", "names": NAMES["celsius"][0], "symbols": NAMES["celsius"][1],
         "display": DISPLAY["celsius"], "affine": {"to_kelvin_offset": "273.15", "scale": "1"}, "exact": True,
         "source": f"NIST SP 811 Appendix B.9: T/K = t/°C + 273.15 ({SP811_B9})"},
        {"id": "fahrenheit", "dimension": "temperature", "names": NAMES["fahrenheit"][0],
         "symbols": NAMES["fahrenheit"][1], "display": DISPLAY["fahrenheit"],
         "affine": {"to_celsius": "(t - 32) / 1.8"}, "exact": True,
         "source": f"NIST SP 811 Appendix B.9: t/°C = (t/°F − 32)/1.8 ({SP811_B9})"},
        {"id": "kelvin", "dimension": "temperature", "names": NAMES["kelvin"][0], "symbols": NAMES["kelvin"][1],
         "display": "kelvin", "affine": {"base": True}, "exact": True, "source": "SI base unit"},
    ]
    return {
        "collection": "units",
        "description": "Common length, mass, volume, time, area, speed and temperature units with conversion "
                       "factors to SI. Factors NIST prints in boldface are exact; the others are rounded to 7 "
                       "significant digits, so conversions that use them are reported as approximate.",
        "source": {"name": "NIST Special Publication 811 (Guide for the Use of the International System of Units), "
                            "Appendix B.8, B.9 and footnotes; SI prefixes from the SI Brochure (BIPM)",
                   "urls": [SP811_B8, SP811_B9, SP811_FOOT, SI_BROCHURE], "retrieved": retrieved,
                   "reuse": "NIST publications are works of the U.S. Government and not subject to copyright in "
                            "the United States."},
        "units": units,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pubchem", type=Path, required=True)
    ap.add_argument("--nist-b8", type=Path, required=True)
    ap.add_argument("--nist-b9", type=Path, required=True)
    ap.add_argument("--nist-footnotes", type=Path, required=True)
    ap.add_argument("--retrieved", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("elements.json", build_elements(a.pubchem, a.retrieved)),
                       ("units.json", build_units(a.nist_b8, a.nist_b9, a.nist_footnotes, a.retrieved))):
        (OUT / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
