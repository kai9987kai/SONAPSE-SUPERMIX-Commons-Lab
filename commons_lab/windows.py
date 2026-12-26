"""Windows are referenced by a document and a byte offset, never by token text."""

import numpy as np

WIDTH = 128
START = 256


def shift(data: bytes, offset=0, length=WIDTH):
    if not 0 <= offset <= len(data) or not 0 <= length <= WIDTH:
        raise ValueError("invalid byte span")
    y = data[offset : offset + length]
    if not y:
        return [], []
    return [data[offset - 1] if offset else START, *y[:-1]], list(y)


def arrays(windows):
    x = np.zeros((len(windows), WIDTH), np.int64)
    y = np.full_like(x, -100)
    for i, (data, off, n) in enumerate(windows):
        if not 0 < n <= WIDTH or off < 0 or off + n > len(data):
            raise ValueError("invalid or empty window")
        x[i, 0] = data[off - 1] if off else START
        y[i, :n] = np.frombuffer(data, np.uint8, n, off)
        x[i, 1:n] = y[i, : n - 1]
    return x, y
