import unicodedata


def normalize(text):
    kept = [" " if c.isspace() else c for c in text.casefold() if unicodedata.category(c)[0] not in "PS"]
    return " ".join("".join(kept).split())


def find_quote(quote, hits, cited=None):
    needle = normalize(quote or "")
    if len(needle) < 8:
        return None
    order = list(range(len(hits)))
    if cited in order:
        order.remove(cited)
        order.insert(0, cited)
    for i in order:
        if needle in normalize(hits[i].chunk.text):
            return i
    return None
