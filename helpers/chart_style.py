"""Colours and axis styling shared by the charts, so the same thing looks the same
everywhere. What the hearing zones are lives in hearing.py; this module only says how
to draw things.
"""
INK, INK_2, GRID = "#191919", "#666666", "#cdcdcd"   # text, secondary text, rules
SHADE = "#eaeaea"                                    # neutral background blocks

# The notes of an interval or chord: base (lowest), upper, and a third note in chords.
BASE_COLOR, UPPER_COLOR, THIRD_COLOR = "#257de0", "#f47230", "#1baf7a"
NOTE_COLORS = [BASE_COLOR, UPPER_COLOR, THIRD_COLOR]

# The two tuning systems, wherever they are compared.
JUST_COLOR, EQUAL_COLOR = "#1baf7a", "#6250d6"

# Roughness: the rough-zone fill, and a light-to-dark ramp for "how rough".
ROUGH_FILL = "#fbe3dc"
ROUGH_RAMP = ["#fbe3dc", "#e34948", "#7a1515"]

# Charts that measure separation in auditory filter widths (ERBs) show 0 to this many.
SEPARATION_AXIS_MAX = 3.0

# Background fill for each hearing zone, by zone name.
ZONE_FILL = {
    "slow beats": "#f1f1f1",
    "rough": ROUGH_FILL,
    "fading": "#fdf1ec",
    "separate bands": "#ffffff",
}


def note_color(k):
    """Colour for the k-th note of an interval or chord (0 = base); extra notes reuse
    the last colour."""
    return NOTE_COLORS[min(k, len(NOTE_COLORS) - 1)]


def rough_cmap():
    """ROUGH_RAMP as a matplotlib colormap (imported lazily, so this module stays
    usable without matplotlib)."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("rough", ROUGH_RAMP)


def tidy_axes(ax, xlabel=None, keep_left=False):
    """The house axis style: no box, a light bottom rule, small grey tick labels."""
    for side in ("top", "right") if keep_left else ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, labelsize=9.5, labelcolor=INK_2)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color=INK_2, labelpad=6)


def shade_zones(ax, zones, x_max=SEPARATION_AXIS_MAX, labels_at=None, fontsize=9):
    """Shade zones (from hearing.zones_at, for one pitch) across an axis measured in
    ERBs (0 to x_max), with a thin rule at each zone boundary, and optionally
    name each zone at height labels_at."""
    for zone in zones:
        hi = min(zone.high, x_max)
        ax.axvspan(zone.low, hi, color=ZONE_FILL[zone.name], lw=0, zorder=0)
        if zone.low > 0:
            ax.axvline(zone.low, color=GRID, lw=0.8, zorder=0.5)
        if labels_at is not None:
            ax.text((zone.low + hi) / 2, labels_at, zone.name, ha="center", va="center",
                    fontsize=fontsize, color=INK_2)
