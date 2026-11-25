"""Random story generator for the "Add Context" button."""

import random

_ADJECTIVES = [
    "ancient", "mysterious", "golden", "silent", "endless", "crumbling",
    "vibrant", "forgotten", "shimmering", "distant", "hidden", "wild",
    "gentle", "fierce", "hollow", "radiant", "stormy", "whispering",
    "tangled", "broken", "luminous", "crawling", "frozen", "blazing",
]
_NOUNS = [
    "forest", "river", "castle", "mountain", "village", "temple",
    "garden", "bridge", "tower", "valley", "island", "cavern",
    "meadow", "harbor", "ruin", "palace", "bridge", "labyrinth",
    "cathedral", "monastery", "plaza", "arctic", "desert", "ocean",
]
_VERBS = [
    "traversed", "discovered", "ignited", "erased", "transformed",
    "unveiled", "shattered", "nurtured", "abandoned", "restored",
    "conjured", "dissolved", "commanded", "whispered", "sheltered",
    "devoured", "illuminated", "crystallized", "eroded", "amplified",
]
_CONNECTORS = [
    "Meanwhile", "However", "Eventually", "Consequently", "Furthermore",
    "In contrast", "At that moment", "Little did they know",
    "As the days passed", "In the shadows", "Beneath the surface",
    "Against all odds", "After long contemplation", "Without warning",
]
_TEMPLATES = [
    "The {adj} {noun} stood at the edge of the {adj2} {noun2}, its surface {verb} by centuries of {noun3}.",
    "{conn}, a {adj} {noun} emerged from the {adj2} {noun2}, carrying the weight of a thousand forgotten {noun3} within its {adj3} core.",
    "Beneath the {adj} {noun}, the {adj2} {noun2} {verb} with an energy that no {noun3} had witnessed in {num} years.",
    "{conn}, the {adj} {noun} and the {adj2} {noun2} collided in a burst of {noun3}, sending {adj3} ripples across the {noun4} expanse.",
    "The {adj} {noun} {verb} the {adj2} {noun2}, revealing a hidden {noun3} that had been {verb2} for {num} generations.",
    "In the heart of the {adj} {noun}, a {adj2} {noun2} {verb} the boundaries of the {noun3}, creating a {adj3} threshold to the {noun4} beyond.",
    "{conn}, every {noun} in the {adj} {noun2} {verb} in unison, their {noun3} resonating through the {adj2} {noun4} like a {adj3} symphony.",
    "The {adj} {noun} had been {verb} by the {adj2} {noun2}, its {noun3} now {adj3} and {verb2} in ways no one had {verb3} possible.",
]


def _fill(template: str) -> str:
    s = template
    s = s.replace("{conn}", random.choice(_CONNECTORS))
    s = s.replace("{adj3}", random.choice(_ADJECTIVES))
    s = s.replace("{adj2}", random.choice(_ADJECTIVES))
    s = s.replace("{adj}", random.choice(_ADJECTIVES))
    s = s.replace("{verb3}", random.choice(_VERBS))
    s = s.replace("{verb2}", random.choice(_VERBS))
    s = s.replace("{verb}", random.choice(_VERBS))
    s = s.replace("{noun4}", random.choice(_NOUNS))
    s = s.replace("{noun3}", random.choice(_NOUNS))
    s = s.replace("{noun2}", random.choice(_NOUNS))
    s = s.replace("{noun}", random.choice(_NOUNS))
    s = s.replace("{num}", str(random.randint(100, 10000)))
    return s


def generate_story(target_tokens: int = 6000) -> str:
    """Generate a pseudo-random story of roughly `target_tokens` tokens.

    ~4 chars per token on average for English, so we aim for
    target_tokens * 4 characters.
    """
    target_chars = target_tokens * 4
    sentences = []
    total = 0
    while total < target_chars:
        s = _fill(random.choice(_TEMPLATES))
        sentences.append(s)
        total += len(s) + 1
    return " ".join(sentences)
