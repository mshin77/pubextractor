---
myst:
  html_meta:
    description: "Functions in the pubextractor Python package for reading documents, extracting values, and computing effect sizes."
---
# API Reference

pubextractor reads research papers and pulls out the values a systematic review or
meta-analysis needs, with every value anchored to its page. Each entry below names what
a function is for and how to call it.

```python
from pubextractor import read_document, load_codebook, extract_values, to_long

pages, grids = read_document("paper.pdf")
codebook = load_codebook("codebook.yml")
records = extract_values(pages, codebook, paper_id="smith2024")
rows = to_long(records)
```

## Reading documents

`read_document(path)`
: Pages and tables from a PDF, Word file, or image.

`read_pdf(path)`, `read_docx(path)`, `read_tables(path)`
: Text, blocks, and tables from one kind of file.

## Codebook and extraction

`load_codebook(source)`, `read_codebook_table(path)`
: A codebook from YAML, a dict, or a spreadsheet.

`extract_values(pages, codebook)`
: One record per extracted value, each with its page and quote.

`to_long(records)`, `to_wide(records)`, `write_csv(rows, path)`
: Extracted values as tables.

## Evidence and search

`search_document(pages, keywords)`
: Keywords in a document, anchored to printed pages.

`extract_fulltext_evidence(path, patterns)`
: Evidence for screening criteria in a PDF.

`highlight_evidence(xlsx_path, patterns)`
: Matched terms colored in a workbook.

## Retrieval

`extract_with_rag(text, queries, respond, model)`
: Answers about a document from retrieved passages.

`score_extractions(extractions)`
: How well each answer is grounded in its source.

## Tables and effect sizes

`extract_table_values(grids)`
: Values from reported tables.

`build_comparisons(records)`, `effect_sizes(comparisons)`
: Treatment and control comparisons and their effect sizes.

`to_metafor(effects)`
: Effect sizes ready for meta-analysis in R.

## Figures

`figure_images(path)`
: Figures in a PDF or Word file.

`read_graph(png)`, `to_scdbayes(rows, path)`
: Data read from single-case graphs.

`read_bars(png, calibration)`, `read_forest(png, calibration)`, `read_scatter(png, calibration)`
: Data read from bar, forest, and scatter plots.

## Study design and correlations

`suggest_design(pages)`
: A suggested study design, for the coder to confirm.

`correlation_matrix(grid)`, `to_matrices(studies, constructs, folder)`
: Correlation tables as matrices.

## Models and provenance

`make_responder(provider, model)`
: A chat function for a local or hosted model.

`check_llm_use(...)`
: Whether a paper may be sent to a language model.

`ProvenanceTracker(stage, task)`
: A record of what a run did.

## Agreement

`evaluate(extracted, coded)`, `kappa(a, b)`, `icc(ratings)`
: Agreement between extraction and human coding.

`write_coding_sheet(records, path)`, `read_coding_sheet(path)`
: Coding sheets for a second coder.
