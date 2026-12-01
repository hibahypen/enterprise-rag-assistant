import os
from pathlib import Path

import pytest

# ragas posts usage statistics unless this is set; tests must not reach the network.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings


def write_pdf(path: Path, pages: list[str]) -> None:
    """Write a minimal valid PDF with one line of Helvetica text per page."""
    n = len(pages)
    font_id = 3 + 2 * n
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids ["
        + " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
        + f"] /Count {n} >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {4 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = b"%PDF-1.4\n"
    offsets = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1")
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode("latin-1")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    ).encode("latin-1")
    path.write_bytes(out)


class CountingEmbeddings(Embeddings):
    """Deterministic fake embeddings that record the size of each batch."""

    def __init__(self, size: int = 32) -> None:
        self._inner = DeterministicFakeEmbedding(size=size)
        self.batches: list[int] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(len(texts))
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)


@pytest.fixture
def fake_embeddings() -> CountingEmbeddings:
    return CountingEmbeddings()


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """A tiny corpus: a 2-page PDF, a Markdown file, a text file, plus files to skip."""
    d = tmp_path / "raw"
    d.mkdir()
    write_pdf(
        d / "policy.pdf",
        [
            "Passwords must be at least fifteen characters long.",
            "Multi-factor authentication is required for remote access.",
        ],
    )
    (d / "notes.md").write_text("# Notes\n\nRisk tolerance is set by leadership.\n", "utf-8")
    (d / "faq.txt").write_text("Incidents are reported within 24 hours.\n", "utf-8")
    (d / "empty.txt").write_text("   \n", "utf-8")
    (d / "data.csv").write_text("a,b\n1,2\n", "utf-8")
    return d
