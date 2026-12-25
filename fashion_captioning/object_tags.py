COLORS = [
    "red", "blue", "green", "black", "white", "yellow", "pink", "purple",
    "orange", "brown", "grey", "gray", "navy", "teal", "coral", "beige",
    "cream", "tan", "gold", "silver", "maroon", "olive", "lilac", "mint",
    "turquoise", "magenta", "lavender", "burgundy", "khaki", "ivory",
    "charcoal", "denim blue", "sky blue", "rose", "blush", "mustard",
    "plum", "indigo", "violet", "peach", "salmon", "chocolate", "coffee",
]

PATTERNS = [
    "striped", "stripes", "floral", "plaid", "checked", "checkered",
    "polka dot", "polka dots", "dotted", "solid", "printed", "print",
    "patterned", "camouflage", "camo", "leopard", "zebra", "animal print",
    "geometric", "abstract", "tie-dye", "tiedye", "gradient", "ombre",
    "paisley", "herringbone", "houndstooth", "argyle", "chevron",
    "colorful", "multicolor", "rainbow", "patchwork", "embroidered",
]

MATERIALS = [
    "cotton", "denim", "leather", "silk", "satin", "lace", "wool",
    "cashmere", "linen", "polyester", "nylon", "spandex", "elastic",
    "velvet", "velour", "chiffon", "mesh", "canvas", "suede", "fur",
    "fleece", "corduroy", "tweed", "knit", "crochet", "sequin",
    "rhinestone", "metallic", "rubber", "plastic", "stainless steel",
    "gold", "silver", "leather", "patent leather", "synthetic",
]

FASHION_OBJECT_TAGS = {
    "jeans": ["jeans", "denim", "jeggings"],
    "clothes": [
        "shirt", "dress", "top", "blouse", "skirt", "pants", "trousers",
        "jacket", "coat", "sweater", "hoodie", "t-shirt", "tshirt", "tee",
        "shorts", "suit", "gown", "robe", "vest", "cardigan", "blazer",
        "jumper", "leggings", "tank top", "crop top", "bodysuit", "jumpsuit",
        "romper", "kimono", "poncho", "overalls", "tracksuit", "sweatpants",
        "cargo", "chinos", "khakis", "culottes", "palazzo", "dhoti", "sari",
        "kilt", "caftan", "tunic", "polo", "henley", "button-down", "pullover",
        "turtleneck", "halter", "tube top", "bikini", "swimsuit", "trunks",
    ],
    "accessories": [
        "bag", "shoes", "boots", "sneakers", "hat", "cap", "belt", "scarf",
        "watch", "necklace", "earrings", "bracelet", "ring", "glasses",
        "sunglasses", "wallet", "purse", "backpack", "gloves", "tie",
        "bowtie", "socks", "stockings", "umbrella", "handbag", "clutch",
        "tote", "satchel", "shoulder bag", "crossbody", "loafers", "heels",
        "sandals", "flats", "wedges", "pumps", "ankle boots", "cufflinks",
        "brooch", "pendant", "bangle", "anklet", "hairband", "headband",
        "hair clip", "hairpin", "tiara", "crown", "mask", "bandana",
        "shawl", "wrap", "stole", "muffler", "snood", "gaiter", "beanie",
        "fedora", "beret", "visor", "cowboy hat", "top hat", "bowler hat",
        "sneaker", "trainer", "canvas", "oxford", "brogue", "moccasin",
        "earring", "bracelet", "necklace", "brooch", "cufflink",
    ],
}

CLOTHING_ITEMS = (
    FASHION_OBJECT_TAGS["jeans"]
    + FASHION_OBJECT_TAGS["clothes"]
    + FASHION_OBJECT_TAGS["accessories"]
)


def extract_object_tags(text):
    text_lower = text.lower()
    found = []
    for tag in CLOTHING_ITEMS:
        if tag in text_lower:
            found.append(tag)
    return sorted(set(found))


def extract_attributes(text):
    text_lower = text.lower()
    colors_found = [c for c in COLORS if c in text_lower]
    patterns_found = [p for p in PATTERNS if p in text_lower]
    materials_found = [m for m in MATERIALS if m in text_lower]
    return {
        "colors": sorted(set(colors_found)),
        "patterns": sorted(set(patterns_found)),
        "materials": sorted(set(materials_found)),
    }


def inject_object_tags(text, sep=":"):
    tags = extract_object_tags(text)
    attrs = extract_attributes(text)
    all_tags = tags + attrs["colors"] + attrs["patterns"] + attrs["materials"]
    if all_tags:
        tag_str = " ".join(sorted(set(all_tags)))
        return f"{tag_str}{sep} {text}"
    return text


def get_category(text):
    text_lower = text.lower()
    for tag_group in ["jeans", "clothes", "accessories"]:
        if any(item in text_lower for item in FASHION_OBJECT_TAGS[tag_group]):
            return tag_group
    return "clothes"


COLOR_HEX = {
    "red": "#ef4444", "blue": "#3b82f6", "green": "#22c55e", "black": "#1a1a1a",
    "white": "#f8f8f8", "yellow": "#eab308", "pink": "#ec4899", "purple": "#a855f7",
    "orange": "#f97316", "brown": "#92400e", "grey": "#6b7280", "gray": "#6b7280",
    "navy": "#1e3a5f", "teal": "#14b8a6", "coral": "#f87171", "beige": "#f5e6d3",
    "gold": "#d4a017", "silver": "#c0c0c0", "maroon": "#800020", "olive": "#808000",
    "cream": "#fffdd0", "tan": "#d2b48c", "ivory": "#fffff0", "burgundy": "#800020",
    "khaki": "#c3b091", "lavender": "#e6e6fa", "mint": "#98fb98", "turquoise": "#40e0d0",
    "magenta": "#ff00ff", "rose": "#ff0080", "blush": "#de5d83", "mustard": "#ffdb58",
    "plum": "#dda0dd", "indigo": "#4b0082", "violet": "#ee82ee", "peach": "#ffdab9",
    "salmon": "#fa8072", "charcoal": "#36454f", "chocolate": "#7b3f00", "coffee": "#6f4e37",
}
