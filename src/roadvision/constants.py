"""The label contract. Every other module imports classes and colours from here.

Names and colours follow the comma10k README. "movable" deliberately covers vehicles *and*
people/animals, so it must never be displayed as "car".
"""

CLASS_NAMES: tuple[str, ...] = ("road", "lane markings", "undrivable", "movable", "my car")

CLASS_COLORS: tuple[tuple[int, int, int], ...] = (
    (0x40, 0x20, 0x20),
    (0xFF, 0x00, 0x00),
    (0x80, 0x80, 0x60),
    (0x00, 0xFF, 0x66),
    (0xCC, 0x00, 0xFF),
)

CLASS_DESCRIPTIONS: tuple[str, ...] = (
    "Drivable surface",
    "Painted lane lines (not arrows or crosswalks)",
    "Everything else, including sky and buildings",
    "Vehicles, people and animals",
    "The recording vehicle and anything attached to it",
)

NUM_CLASSES = len(CLASS_NAMES)
ID_TO_COLOR = dict(enumerate(CLASS_COLORS))
COLOR_TO_ID = {color: i for i, color in ID_TO_COLOR.items()}

# Sixth class, present only in the interior-camera imgsd/masksd data. It is listed so the
# validator can name it when rejecting a mask; it is never mapped to a training ID.
INTERIOR_ONLY_COLOR = (0x00, 0xCC, 0xFF)

UNKNOWN_ID = 255

DISCLAIMER = (
    "Research visualization only. Not for vehicle control or any safety-critical driving decision."
)


def slug(name: str) -> str:
    return name.replace(" ", "_")


def hex_color(class_id: int) -> str:
    return "#{:02x}{:02x}{:02x}".format(*CLASS_COLORS[class_id])
