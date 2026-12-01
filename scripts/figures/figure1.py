"""Figure 1: one puzzle with two valid arrangements, and which of them each reply gives.

The upper part shows the question and the two arrangements, which differ in who loves soccer and who loves
basketball. The lower part has one square per reply, for six models under four prompts: the unmodified
prompt, the prompt with an added clue that leaves only arrangement 2, the prompt with every value list
reversed, and prompts shuffled anew for each request. "Predicted" names the arrangement that a
house-by-house search reaches first when it tries the values in their listed order. The data file also has
the replies to the clue for arrangement 1, which are not drawn (no panel letter).
"""

from __future__ import annotations

from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

from style import CM, COLUMN_WIDTH, LABEL_SIZE, LETTER_SIZE, LINE_WIDTH, MODELS, TEXT, TEXT_SIZE, new_figure, read_rows

HEIGHT = 4.65
FIRST, SECOND, INVALID = "#2166ac", "#d6604d", "#d4d4d4"  # squares: arrangement 1, arrangement 2, invalid reply
FIRST_FILL, SECOND_FILL, SHARED_FILL = "#dfe9f4", "#f9e2dc", "#ececec"
MUTED, CARD, BUBBLE, PERSON = "#666666", "#f3f5f8", "#e9edf2", "#8a94a6"
ROOF, WALL, GROUND = "#56616f", "#dde3ea", "#c3cad3"
LINE_PITCH = 0.25
HOUSE_HEIGHT = 0.47

QUESTION = ("3 houses, 3 people.  “Eric is in the second house.” …",
            "“Any arrangement that satisfies every clue is acceptable.”")
HOUSES = [  # name, nationality, sport in arrangement 1, sport in arrangement 2
    ("Arnold", "Swede", "tennis", "tennis"),
    ("Eric", "Brit", "basketball", "soccer"),
    ("Peter", "Dane", "soccer", "basketball"),
]
PANELS = {  # title, width relative to the others
    "A": ("original", 1.0), "B": ("+ clue", 0.75), "C": ("reversed", 1.0), "D": ("shuffled", 1.0),
}


def draw() -> Figure:
    fig = new_figure(COLUMN_WIDTH, HEIGHT)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, COLUMN_WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")
    renderer = fig.canvas.get_renderer()

    def text(x: float, y: float, content: str, **options):
        options = {"fontsize": TEXT_SIZE, "color": TEXT, "ha": "left", "va": "center", "zorder": 4} | options
        return ax.text(x, y, content, **options)

    def width(artist) -> float:
        box = artist.get_window_extent(renderer)
        return (box.x1 - box.x0) / fig.dpi / CM

    def line(x: float, y: float, *pieces: tuple[str, dict]) -> float:
        """Pieces of text in different styles, one after the other; returns the right edge."""
        for content, options in pieces:
            x += width(text(x, y, content, **options))
        return x

    def rounded(x: float, y: float, w: float, h: float, radius: float, colour: str, zorder: int) -> None:
        style = f"round,pad=0,rounding_size={radius}"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=colour, edgecolor="none", zorder=zorder))

    def box(x: float, y: float, w: float, h: float, colour: str, zorder: int = 2) -> None:
        ax.add_patch(Rectangle((x, y), w, h, facecolor=colour, edgecolor="none", zorder=zorder))

    def pill(x: float, y: float, label: str, fill: str, colour: str, weight: str) -> None:
        w = width(text(x, y, label, color=colour, fontweight=weight, ha="center")) + 0.16
        rounded(x - w / 2, y - 0.1, w, 0.2, 0.1, fill, 2)

    def house(x: float, y: float, number: int) -> None:
        wall_width, wall_height, eaves = 0.54, 0.30, 0.06
        left, right, top = x - wall_width / 2, x + wall_width / 2, y + wall_height
        box(x + 0.13, top + 0.02, 0.065, 0.13, ROOF)  # chimney
        box(left, y, wall_width, wall_height, WALL)
        corners = [(left - eaves, top - 0.01), (x, y + HOUSE_HEIGHT), (right + eaves, top - 0.01)]
        ax.add_patch(Polygon(corners, closed=True, facecolor=ROOF, edgecolor=ROOF, linewidth=LINE_WIDTH,
                             joinstyle="round", zorder=3))
        box(x + 0.07, y, 0.1, 0.17, ROOF, 3)  # door
        text(x - 0.1, y + wall_height / 2, str(number), fontweight="bold", color=ROOF, ha="center")

    bold = {"fontweight": "bold"}
    muted = {"color": MUTED}
    top = HEIGHT - 0.04

    # The question in a speech bubble.
    left, height = 0.36, 2 * LINE_PITCH + 0.16
    rounded(left, top - height, COLUMN_WIDTH - left - 0.02, height, 0.12, BUBBLE, 1)
    ax.add_patch(Polygon([(left + 0.02, top - 0.13), (left - 0.1, top - 0.19), (left + 0.02, top - 0.25)],
                         closed=True, facecolor=BUBBLE, edgecolor="none", zorder=1))
    ax.add_patch(Circle((0.15, top - 0.15), 0.055, facecolor=PERSON, edgecolor="none", zorder=2))
    rounded(0.055, top - 0.33, 0.19, 0.11, 0.05, PERSON, 2)
    text(left + 0.1, top - 0.08 - 0.5 * LINE_PITCH, QUESTION[0], **muted)
    text(left + 0.1, top - 0.08 - 1.5 * LINE_PITCH, QUESTION[1])

    # The two valid arrangements: three houses with their residents, and one row of sports per arrangement.
    street = 1.88
    step = (COLUMN_WIDTH - street - 0.02) / 3
    ground = top - height - 0.16 - HOUSE_HEIGHT
    centres = [street + (k + 0.5) * step for k in range(3)]
    for number, x in enumerate(centres, 1):
        house(x, ground, number)
    ax.plot([street - 0.02, COLUMN_WIDTH - 0.04], [ground, ground], color=GROUND, linewidth=LINE_WIDTH,
            solid_capstyle="round", zorder=1)
    middle = ground + HOUSE_HEIGHT / 2 - 0.02
    text(0.04, middle + LINE_PITCH / 2, "Two valid", fontsize=LABEL_SIZE, **bold)
    text(0.04, middle - LINE_PITCH / 2, "arrangements", fontsize=LABEL_SIZE, **bold)
    names = ground - 0.17
    rows = (names - 0.27, names - 0.27 - 0.25)
    for x, (name, nationality, *sports) in zip(centres, HOUSES):
        pieces = [(name, bold), (f", {nationality}", muted)]
        probes = [text(0, -5, content, **options) for content, options in pieces]  # measured outside the figure
        line(x - sum(width(probe) for probe in probes) / 2, names, *pieces)
        for probe in probes:
            probe.remove()
        for y, sport, fill, colour in zip(rows, sports, (FIRST_FILL, SECOND_FILL), (FIRST, SECOND)):
            if sports[0] == sports[1]:
                pill(x, y, sport, SHARED_FILL, MUTED, "normal")
            else:
                pill(x, y, sport, fill, colour, "bold")
    text(0.04, rows[0], "arrangement 1", color=FIRST, **bold)
    text(0.04, rows[1], "arrangement 2", color=SECOND, **bold)

    # One square per reply.
    replies = {(row["panel"], row["model"]): row for row in read_rows("figure1_replies.csv")}
    labels, row_height, square, pitch = 1.98, 0.25, 0.064, 0.08
    unit = (COLUMN_WIDTH - labels - 0.02) / sum(share for _, share in PANELS.values())
    heading = rows[1] - 0.2
    title_y, note_y = heading - 0.12, heading - 0.12 - LINE_PITCH
    first_row = note_y - 0.17
    last_row = first_row - len(MODELS) * row_height
    text(0.04, title_y, "Six models", fontsize=LABEL_SIZE, **bold)
    x = labels
    for letter, (title, share) in PANELS.items():
        panel_width = unit * share
        rounded(x + 0.03, last_row - 0.04, panel_width - 0.06, heading + 0.03 - (last_row - 0.04), 0.09, CARD, 0)
        line(x + 0.08, title_y, (f"{letter} ", {"fontsize": LETTER_SIZE, **bold}), (title, {}))
        any_row = replies[letter, next(iter(MODELS))]
        target = any_row["predicted"] or any_row["cued"]
        note = "predicted " if any_row["predicted"] else "for " if any_row["cued"] else "per request"
        line(x + 0.08, note_y, (note, muted), (target, {"color": FIRST if target == "1" else SECOND, **bold}))
        per_line = 8 if any_row["requests"] == "8" else 16
        for index, model in enumerate(MODELS):
            row = replies[letter, model]
            colours = ([FIRST] * int(row["arrangement_1"]) + [SECOND] * int(row["arrangement_2"])
                       + [INVALID] * int(row["invalid"]))
            left = x + (panel_width - per_line * pitch + (pitch - square)) / 2
            upper = first_row - (index + 0.5) * row_height + len(colours) / per_line / 2 * pitch
            for k, colour in enumerate(colours):
                box(left + k % per_line * pitch, upper - (k // per_line + 1) * pitch + (pitch - square) / 2,
                    square, square, colour)
        x += panel_width
    for index, style in enumerate(MODELS.values()):
        text(labels - 0.05, first_row - (index + 0.5) * row_height, style.label.removesuffix("-A4B"), ha="right")

    # Key.
    x, y, size = 0.04, last_row - 0.24, 0.09
    for colour, label in ((FIRST, "arrangement 1"), (SECOND, "arrangement 2"), (INVALID, "invalid")):
        box(x, y - size / 2, size, size, colour)
        x += size + 0.05 + width(text(x + size + 0.05, y, label)) + 0.25
    text(COLUMN_WIDTH - 0.04, y, "one square = one reply", ha="right", **muted)
    return fig
