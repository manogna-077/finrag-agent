"""Step 1: turn annual-report PDFs into page-level JSONL records.

PDFs must be named COMPANY_FY.pdf, e.g. Infosys_FY24.pdf, TCS_FY23.pdf.

Usage:
    python -m src.ingest.parse                  # fast, PyMuPDF (good for Day 1)
    python -m src.ingest.parse --engine docling # slower, keeps tables (Week 5)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["pymupdf", "docling"], default="pymupdf")
    args = ap.parse_args()
    parser = parse_docling if args.engine == "docling" else parse_pymupdf

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs in {RAW_DIR}. Download a few annual reports first.")
        return
    for pdf in tqdm(pdfs, desc="Parsing"):
        meta = meta_from_name(pdf.stem)
        out = PROCESSED_DIR / f"{pdf.stem}.jsonl"
        n = 0
        with out.open("w", encoding="utf-8") as f:
            for rec in parser(pdf):
                f.write(json.dumps({**meta, "source": pdf.name, **rec}, ensure_ascii=False) + "\n")
                n += 1
        print(f"  {pdf.name}: {n} records -> {out.name}")


if __name__ == "__main__":
    main()
