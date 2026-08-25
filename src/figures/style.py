"""House figure style: the solar-forecast palette, readable labels.

Every figure in the repo draws from one palette and names classes in
words - Y02 codes are for the data files, not for readers.
"""
INK = "#1a1a19"
BLUE = "#2a78d6"
ORANGE = "#d97706"   # diverging counterpart to BLUE, validated pair
GRAY = "#b9b8b0"
DARKGRAY = "#8f8e86"
MUTED = "#3f3e3b"
GRID = "#e6e5e0"
SPINE = "#c3c2b7"

CLASS_NAMES = {
    "Y02E": "Energy",
    "Y02T": "Transport",
    "Y02D": "Computing & networks",
    "Y02P": "Production & industry",
    "Y02B": "Buildings & lighting",
    "Y02A": "Climate adaptation",
    "Y02W": "Waste & recycling",
    "Y02C": "CO2 capture",
}


def readable(labels) -> list[str]:
    """Human names for Y02 codes, wrapped to fit as tick labels."""
    names = []
    for label in labels:
        name = CLASS_NAMES[label]
        if " & " in name:
            name = name.replace(" & ", "\n& ")
        elif len(name) > 12:
            name = name.replace(" ", "\n", 1)
        names.append(name)
    return names


def style(axes) -> None:
    """Apply the house look: quiet spines, y-grid, muted ticks."""
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(SPINE)
    axes.tick_params(colors=MUTED, labelsize=10, length=0)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
