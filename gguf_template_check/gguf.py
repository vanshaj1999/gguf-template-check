"""Read GGUF headers: chat template and metadata, header bytes only."""

import struct
from pathlib import Path

# Real headers with a 256k vocab stay well under this; a bigger one means a damaged length field
MAX_HEADER = 256 << 20
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q",
           12: "<d"}


class NeedMore(Exception):
    pass


class Reader:
    def __init__(self, buf: bytes):
        self.b, self.i = buf, 0

    def take(self, n: int) -> bytes:
        if self.i + n > len(self.b):
            raise NeedMore
        out = self.b[self.i:self.i + n]
        self.i += n
        return out

    def num(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.take(self.num("<Q")).decode("utf-8", "replace")

    def value(self, t: int):
        if t in SCALARS:
            return self.num(SCALARS[t])
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.num("<I"), self.num("<Q")
            if et in SCALARS:
                self.take(struct.calcsize(SCALARS[et]) * n)
            elif et == 8:
                for _ in range(n):
                    self.take(self.num("<Q"))
            else:
                for _ in range(n):
                    self.value(et)
            return None
        raise ValueError(f"unknown gguf type {t}")


def _scan(path: Path, want: str | None):
    """Walk the key-value section of one GGUF header, reading only as much as it needs."""
    size = 8 << 20
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            buf = f.read(size)
            r = Reader(buf)
            try:
                if r.take(4) != b"GGUF":
                    raise ValueError(f"{path} is not a GGUF file")
                version = r.num("<I")
                if version not in (2, 3):
                    raise ValueError(f"{path} is GGUF version {version}; only versions 2 and 3 are supported")
                r.num("<Q")
                out = {}
                for _ in range(r.num("<Q")):
                    key, kind = r.string(), r.num("<I")
                    value = r.value(kind)
                    if want is not None:
                        if key == want:
                            return value
                    elif value is not None:
                        out[key] = value
                if want is not None:
                    return None
                return out
            except NeedMore:
                if len(buf) < size:
                    raise ValueError(f"{path} ends inside its header") from None
                if size >= MAX_HEADER:
                    raise ValueError(f"{path} has a header over {MAX_HEADER >> 20} MB, so it is "
                                     "probably damaged") from None
                size *= 2


def local_template(path: Path) -> str | None:
    """The tokenizer.chat_template value from a local .gguf file, or None."""
    return _scan(Path(path), "tokenizer.chat_template")


def read_metadata(path: Path) -> dict:
    """Every scalar key-value pair in the header. Arrays are skipped without reading them."""
    return _scan(Path(path), None)
