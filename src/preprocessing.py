"""Prepare text for analysis without changing the recorded query."""

import unicodedata


def preprocess_text(text: str) -> str:
    """Normalize Unicode and spacing while preserving case and punctuation."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def duplicate_key(text: str) -> str:
    """Ignore case, punctuation and spacing for conservative duplicate checks."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    folded = folded.replace("’", "").replace("'", "")
    words = "".join(character if character.isalnum() else " " for character in folded)
    return " ".join(words.split())
