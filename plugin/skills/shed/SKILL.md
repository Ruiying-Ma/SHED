---
name: shed
description: Answer questions about long documents (PDF, Markdown, HTML, DOCX) such as reports, contracts, filings, papers, standards and manuals by navigating their table of contents and reading only the relevant sections, instead of loading the whole file. Use when the user asks about the contents of a document file, or when a document is too long to read at once.
---

# Reading documents by section with SHED

SHED builds a document's section hierarchy and gives you a numbered table of
contents (TOC). Read the TOC first, then fetch only the sections you need. This
is usually more accurate and much cheaper than reading the whole document.

## Workflow

1. Get the document's table of contents (TOC) and its `doc_id`: call `index_document(path)` for a document you have not indexed yet, or `get_toc(doc_id)` for one you have. `list_documents()` lists the indexed documents and their `doc_id`s.
2. Use the TOC to identify the sections relevant to the query.
3. Call `read_section(doc_id, section_id)` **as needed** to retrieve their content.
4. Answer the query.

When you answer, cite the headings you used, so the user can check them.

## Tools

### `index_document(path, backend="auto", fast=true, include_list_items=false, strip_numbering=false)`

Builds the document's section hierarchy and returns its `doc_id` and TOC. Call it once for each
document you have not indexed yet. Indexing is cached, so calling it again on the same file is
cheap.

- `path`: a PDF, Markdown, HTML or DOCX file.
- `backend`: leave `auto` in most cases. The other values are `huridocs`, `outline` (PDF
  bookmarks), `markdown`, `html` and `docx`. PDFs without bookmarks use the Huridocs layout service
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

- `doc_id`: the `doc_id` of the document, as returned by `index_document`.
- `max_depth`: the number of TOC levels to show, counted from the top level, or from `section_id`
  when given (1 = only that level).
- `section_id`: show only this section and its subsections.

### `read_section(doc_id, section_id, part=1)`

Retrieves the content of a specific section in the document: its heading and text, including
all of its subsections. The `section_id` corresponds to the number prefix in the TOC (the part
before `|`). Read a parent to get a whole chapter, or a leaf to get one part. Section `0` holds
the text before the first heading. A long section is split into parts of about 20,000
characters, counted from the start of the section. Each part starts and ends with a note such as
`[part 1/3 of section x]`; pass `part=2`, `part=3`, ... to read the rest.

- `doc_id`: the `doc_id` of the document, as returned by `index_document`.
- `section_id`: the number prefix in the TOC (the part before `|`) that identifies the section to
  read. For example, if the TOC entry is `1.1.1 | 1.1 Subsection A1`, the `section_id` would be
  `1.1.1`.
- `part`: which part of a long section to return; part 1 is the beginning of the section.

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
