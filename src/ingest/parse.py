"""Step 1: turn annual-report PDFs into page-level JSONL records.

PDFs must be named COMPANY_FY.pdf, e.g. Infosys_FY24.pdf, TCS_FY23.pdf.

Usage:
    python -m src.ingest.parse                  # auto: first PDF reader that loads on this machine
    python -m src.ingest.parse --engine pypdf   # force one reader
    python -m src.ingest.parse --engine docling # slower, keeps tables

"auto" tries PyMuPDF, then pypdfium2, then pypdf (pure Python). Some Windows machines
(Smart App Control) block the compiled readers; pypdf has no compiled code, so it always loads.
"""
import argparse
import json

from tqdm import tqdm

from src.config import PROCESSED_DIR, RAW_DIR


def meta_from_name(stem: str) -> dict:
    company, _, year = stem.rpartition("_")
    if not company:
        raise ValueError(f"Rename {stem}.pdf to COMPANY_FY.pdf, e.g. Infosys_FY24.pdf")
    return {"company": company.replace("-", " "), "year": year.upper()}


def parse_pymupdf(path):
    import pymupdf

    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                yield {"page": i, "type": "text", "text": text}


def parse_pypdfium2(path):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        for i in range(len(pdf)):
            text = pdf[i].get_textpage().get_text_range().strip()
            if text:
                yield {"page": i + 1, "type": "text", "text": text}
    finally:
        pdf.close()


def parse_pypdf(path):
    from pypdf import PdfReader

    for i, page in enumerate(PdfReader(str(path)).pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:  # a single broken page shouldn't stop the whole report
            text = ""
        if text:
            yield {"page": i, "type": "text", "text": text}


def pick_engine():
    """Return the first PDF reader whose library loads on this machine."""
    checks = [("pymupdf", "pymupdf", parse_pymupdf), ("pypdfium2", "pypdfium2", parse_pypdfium2), ("pypdf", "pypdf", parse_pypdf)]
    for name, module, fn in checks:
        try:
            __import__(module)
            return name, fn
        except (ImportError, OSError) as e:
            print(f"  {name} unavailable ({str(e).splitlines()[0][:80]})")
    raise SystemExit("No PDF reader could load. Run: uv pip install pypdf")


def parse_docling(path):
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc import TableItem, TextItem

    doc = DocumentConverter().convert(str(path)).document
    pages: dict[int, list[str]] = {}
    for item, _level in doc.iterate_items():
        if not getattr(item, "prov", None):
            continue
        page = item.prov[0].page_no
        if isinstance(item, TableItem):
            yield {"page": page, "type": "table", "text": item.export_to_markdown(doc=doc)}
        elif isinstance(item, TextItem) and item.text.strip():
            pages.setdefault(page, []).append(item.text.strip())
    for page, parts in sorted(pages.items()):
        yield {"page": page, "type": "text", "text": "\n".join(parts)}


def run(engine: str = "auto") -> list[str]:
    """Parse every PDF in data/raw. Returns one summary line per file (also printed)."""
    engines = {"pymupdf": parse_pymupdf, "pypdfium2": parse_pypdfium2, "pypdf": parse_pypdf, "docling": parse_docling}
    if engine == "auto":
        name, parser = pick_engine()
    else:
        name, parser = engine, engines[engine]
    print(f"Using PDF reader: {name}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs in {RAW_DIR}. Download a few annual reports first.")
        return []
    lines = []
    for pdf in tqdm(pdfs, desc="Parsing"):
        meta = meta_from_name(pdf.stem)
        out = PROCESSED_DIR / f"{pdf.stem}.jsonl"
        n = 0
        with out.open("w", encoding="utf-8") as f:
            for rec in parser(pdf):
                f.write(json.dumps({**meta, "source": pdf.name, **rec}, ensure_ascii=False) + "\n")
                n += 1
        line = f"{pdf.name}: {n} records -> {out.name}"
        print("  " + line)
        lines.append(line)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["auto", "pymupdf", "pypdfium2", "pypdf", "docling"], default="auto")
    run(ap.parse_args().engine)


if __name__ == "__main__":
    main()
