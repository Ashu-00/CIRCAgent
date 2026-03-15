#!/usr/bin/env python3
"""
GUI utilities for NEWLIFE — netlist parser and schemdraw schematic renderer.
"""

import io
import os
import re
from typing import List, Dict, Any, Optional

import matplotlib
matplotlib.use("Agg")  # headless backend — must be set before importing schemdraw


# Map SPICE element prefix → human-readable type
_PREFIX_TYPES = {
    "R": "Resistor",
    "C": "Capacitor",
    "L": "Inductor",
    "D": "Diode",
    "V": "Voltage Source",
    "I": "Current Source",
    "E": "Op-Amp (VCVS)",
    "F": "CCCS",
    "G": "VCCS",
    "H": "CCVS",
    "Q": "BJT",
    "M": "MOSFET",
    "J": "JFET",
    "X": "Subcircuit",
    "K": "Mutual Inductance",
}

# Ground node aliases
_GROUND = {"0", "gnd", "vss", "agnd", "dgnd"}


def _is_ground(node: str) -> bool:
    return node.lower() in _GROUND


def _fmt_value(value: str, maxlen: int = 20) -> str:
    v = value.strip()
    return v[:maxlen - 1] + "…" if len(v) > maxlen else v


def parse_netlist(netlist: str) -> List[Dict[str, Any]]:
    """
    Parse a SPICE netlist string into a list of component dicts.

    Each dict has keys: name, type, nodes (list), value (str), raw (str).
    Lines starting with '*', '.', or '+' are skipped.
    """
    components = []

    for raw_line in netlist.splitlines():
        line = raw_line.strip()

        # Skip empty, comments, commands, continuation lines, title (first non-empty line handled below)
        if not line or line.startswith(("*", ".", "+")):
            continue

        parts = line.split()
        if len(parts) < 3:
            continue

        name = parts[0].upper()
        prefix = name[0]

        if prefix not in _PREFIX_TYPES:
            continue

        comp_type = _PREFIX_TYPES[prefix]

        # Parse nodes and value by element type
        if prefix in ("R", "C", "L", "D"):
            nodes = parts[1:3]
            value = " ".join(parts[3:]) if len(parts) > 3 else ""
        elif prefix in ("V", "I"):
            nodes = parts[1:3]
            value = " ".join(parts[3:]) if len(parts) > 3 else ""
        elif prefix == "E":
            # E name n+ n- nc+ nc- gain
            nodes = parts[1:5] if len(parts) >= 5 else parts[1:3]
            value = parts[5] if len(parts) > 5 else ""
        elif prefix in ("F", "G", "H"):
            nodes = parts[1:3]
            value = " ".join(parts[3:]) if len(parts) > 3 else ""
        elif prefix == "Q":
            # Q name collector base emitter [bulk] model
            nodes = parts[1:4]
            value = parts[4] if len(parts) > 4 else ""
        elif prefix == "M":
            # M name drain gate source bulk model
            nodes = parts[1:5]
            value = parts[5] if len(parts) > 5 else ""
        elif prefix == "X":
            # X name nodes... subckt_name — last token is the model name
            nodes = parts[1:-1]
            value = parts[-1]
        else:
            nodes = parts[1:3]
            value = " ".join(parts[3:]) if len(parts) > 3 else ""

        # Normalise ground aliases to "0"
        nodes = ["0" if n.lower() in _GROUND else n for n in nodes]

        components.append({
            "name": name,
            "type": comp_type,
            "nodes": nodes,
            "value": _fmt_value(value),
            "raw": raw_line.strip(),
        })

    return components


def render_schematic(components: List[Dict[str, Any]]) -> Optional[bytes]:
    """
    Render a circuit schematic from parsed components using schemdraw.

    Returns PNG bytes on success, or None if schemdraw is unavailable or
    the topology is too complex for automatic layout.
    """
    if not components:
        return None

    try:
        import schemdraw  # noqa: F401
    except ImportError:
        return None

    try:
        return _draw_schematic(components)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Internal schematic drawing logic
# ---------------------------------------------------------------------------

def _draw_schematic(components: List[Dict[str, Any]]) -> bytes:
    """Attempt to draw the schematic. Raises on failure (caller catches)."""
    import schemdraw
    import schemdraw.elements as elm

    # Classify components
    sources = [c for c in components if c["name"][0] in ("V", "I")]
    series = [
        c for c in components
        if c["name"][0] in ("R", "C", "L", "D", "E")
        and not any(_is_ground(n) for n in c["nodes"])
    ]
    shunts = [
        c for c in components
        if c["name"][0] in ("R", "C", "L", "D")
        and any(_is_ground(n) for n in c["nodes"])
    ]

    # Bail on very complex topologies that won't lay out cleanly
    if len(components) > 14:
        raise ValueError("Too many components for auto-layout")

    d = schemdraw.Drawing(fontsize=10, show=False)
    d.config(unit=3.2)

    v_elem = None

    # --- Voltage / current source (left side, going up) ---
    if sources:
        src = sources[0]
        raw_val = src["value"].upper()
        if src["name"][0] == "I":
            el = elm.SourceI()
        elif "SIN" in raw_val or "AC" in raw_val:
            el = elm.SourceSin()
        else:
            el = elm.SourceV()
        v_elem = d.add(
            el.up()
            .label(src["name"], loc="left")
            .label(_fmt_value(src["value"], 14), loc="right")
        )
        d.add(elm.Line().right().length(0.6))

    # --- Main signal path (series elements, left to right) ---
    junction_positions: Dict[str, Any] = {}  # node_name → schemdraw endpoint

    for comp in series:
        prefix = comp["name"][0]
        top_lbl = comp["name"]
        bot_lbl = _fmt_value(comp["value"], 12)

        if prefix == "R":
            elem = d.add(
                elm.Resistor().right()
                .label(top_lbl, loc="top")
                .label(bot_lbl, loc="bottom")
            )
        elif prefix == "C":
            elem = d.add(
                elm.Capacitor().right()
                .label(top_lbl, loc="top")
                .label(bot_lbl, loc="bottom")
            )
        elif prefix == "L":
            elem = d.add(
                elm.Inductor2().right()
                .label(top_lbl, loc="top")
                .label(bot_lbl, loc="bottom")
            )
        elif prefix == "D":
            elem = d.add(elm.Diode().right().label(top_lbl, loc="top"))
        elif prefix == "E":
            elem = d.add(elm.Opamp().right().anchor("in1"))
            d.add(elm.Label().at(elem.center).label(top_lbl))
        else:
            continue

        # Map the element's output node to its endpoint position
        if len(comp["nodes"]) >= 2:
            junction_positions[comp["nodes"][1]] = elem.end

    # Output marker
    d.add(elm.Dot().label("Vout", loc="right"))

    # --- Shunt components (going down from junctions to ground) ---
    for comp in shunts:
        # Find the non-ground node to attach at
        attach_node = next(
            (n for n in comp["nodes"] if not _is_ground(n)), None
        )
        if attach_node and attach_node in junction_positions:
            pos = junction_positions[attach_node]
        elif junction_positions:
            pos = next(iter(junction_positions.values()))
        else:
            continue

        d.add(elm.Dot().at(pos))

        prefix = comp["name"][0]
        lbl_r = comp["name"]
        lbl_l = _fmt_value(comp["value"], 10)

        if prefix == "R":
            d.add(
                elm.Resistor().at(pos).down()
                .label(lbl_r, loc="right")
                .label(lbl_l, loc="left")
            )
        elif prefix == "C":
            d.add(
                elm.Capacitor().at(pos).down()
                .label(lbl_r, loc="right")
                .label(lbl_l, loc="left")
            )
        elif prefix == "L":
            d.add(
                elm.Inductor2().at(pos).down()
                .label(lbl_r, loc="right")
            )
        elif prefix == "D":
            d.add(elm.Diode().at(pos).down().label(lbl_r, loc="right"))

        d.add(elm.Ground())

    # --- Ground / return path for the source ---
    if v_elem is not None:
        d.add(elm.Ground().at(v_elem.start))

    # --- Render to PNG bytes via temp file (schemdraw 0.22 save() takes a path) ---
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as _f:
        _tmp = _f.name
    try:
        d.save(_tmp, dpi=130)
        with open(_tmp, "rb") as _f:
            return _f.read()
    finally:
        try:
            os.unlink(_tmp)
        except OSError:
            pass
