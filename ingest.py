from dataclasses import dataclass

import config


@dataclass
class Chunk:
    source: str
    index: int
    text: str


def split_text(text, size, overlap):
    text = " ".join(text.split())
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        space = text.find(" ", start, end)
        if space != -1:
            start = space + 1
    return pieces


def load_chunks(size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    chunks = []
    for path in sorted(config.DATA_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for i, piece in enumerate(split_text(text, size, overlap)):
            chunks.append(Chunk(path.name, i, piece))
    return chunks
