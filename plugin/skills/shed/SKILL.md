---
name: shed
description: Answer questions about long documents (PDF, Markdown, HTML, DOCX) such as reports, contracts, filings, papers, standards and manuals by navigating their table of contents and reading only the relevant sections, instead of loading the whole file. Use when the user asks about the contents of a document file, or when a document is too long to read at once.
---

# Reading documents by section with SHED

SHED builds a document's section hierarchy and gives you a numbered table of
contents (TOC). Read the TOC first, then fetch only the sections you need. This
is usually more accurate and much cheaper than reading the whole document.

## Workflow

Call `index_document(path)` to get the document's table of contents (TOC) and its `doc_id`.

You can use the tool `read_section(doc_id, section_id)` to retrieve the content of a specific section in the document. The `section_id` corresponds to the number prefix in the TOC (the part before `|`).
Use the TOC to identify relevant sections, and call `read_section` **as needed** to retrieve their content. Then, answer the query.

When you answer, cite the headings you used, so the user can check them.

## Tools

### `index_document(path, backend="auto", fast=true, include_list_items=false, strip_numbering=false)`

Builds the document's section hierarchy and returns its `doc_id` and TOC. Call it first for
every document. Indexing is cached, so calling it again on the same file is cheap.

- `path`: a PDF, Markdown, HTML or DOCX file.
- `backend`: leave `auto` in most cases. PDFs without bookmarks use the Huridocs layout service
  (Docker), which SHED starts automatically the first time. That download is several GB, so tell
  the user before the first such run. PDFs with bookmarks, and Markdown, HTML and DOCX files,
  need nothing extra.
- `fast`: for Huridocs, uses the quicker models (default LightGBM). Set to `false` to use the slower VGT
  model, which the paper used and which can find different headers.
- `include_list_items`: set to `true` for documents whose clauses are numbered list items (e.g., contracts), so
  each clause becomes a section.
- `strip_numbering`: set to `true` to remove the document's own numbering, e.g. "Item 7." or
  "1.2", from headings.

### `get_toc(doc_id, max_depth=None, section_id=None)`

Returns the TOC of an indexed document, or of one of its sections. For a very long TOC, you can
call it with `max_depth=2` to see only the top two levels. Then, to see the subsections of a
part that looks relevant, call it with that part's `section_id`, e.g.
`get_toc(doc_id, section_id="3.2", max_depth=2)` shows section 3.2 and its children.

### `read_section(doc_id, section_id, page=1)`

Returns the heading and text of a section, including all of its subsections. Read a parent to
get a whole chapter, or a leaf to get one part. Section `0` holds the text before the first
heading. Long sections come in pages; pass `page=2`, `page=3`, ... to continue.

### `list_documents()`

Lists the documents indexed in this session, with their `doc_id`s.

## Reading the TOC

- Each line of TOC represents a single section in the document.
- The lines are listed in the document's reading order.
- Each line begins with a number prefix that indicates the section's hierarchy level. The prefix is separated from the section title by `|`.
- The section title itself may contain numbers. The hierarchy level is determined **only** by the number prefix, **not** by any numbers in the section title.
- Section `0`, when present, holds the text that comes before the first heading, such as a title page, an abstract or a contract preamble.

**Example:**

```
1 | Title
1.1 | 1 Section A
1.1.1 | 1.1 Subsection A1
1.2 | Section B
```

- `1 | Title` indicates that "Title" is the top-level section.
- `1.1 | 1 Section A` indicates that "1 Section A" is a second-level section under "Title".
- `1.1.1 | 1.1 Subsection A1` indicates that "1.1 Subsection A1" is a subsection under "1 Section A".
- `1.2 | Section B` indicates that "Section B" is another second-level section under "Title".
- Numbers inside the titles (e.g., "1 Section A" or "1.1 Subsection A1") are part of the section name and **do not affect the hierarchy**. The hierarchy is determined **only** by the number prefix before the `|`.

You can use the TOC to understand the document's structure and help answer the query.
