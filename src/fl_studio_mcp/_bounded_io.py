"""Size-limited reads of regular files without reserving the entire limit."""
from typing import BinaryIO


def read_bounded(stream: BinaryIO, limit: int, size: int) -> bytes:
    """Read through EOF or the first excess byte. Treat the size only as a hint."""
    wanted = min(size, limit) + 1
    data = stream.read(wanted)
    if len(data) < wanted or len(data) > limit:
        return data
    # The file grew after stat. Keep the sentinel even if it continues to grow.
    chunks = [data]
    remaining = limit + 1 - len(data)
    while remaining:
        block = stream.read(min(remaining, 1024 * 1024))
        if not block:
            break
        chunks.append(block)
        remaining -= len(block)
    return b"".join(chunks)
