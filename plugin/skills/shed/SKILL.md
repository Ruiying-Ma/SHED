---
name: shed
description: Answer questions about long documents (PDF, Markdown, HTML, DOCX) such as reports, contracts, filings, papers, standards and manuals by navigating their table of contents and reading only the relevant sections, instead of loading the whole file. Use when the user asks about the contents of a document file, or when a document is too long to read at once.
---

# Reading documents by section with SHED

SHED builds a document's section hierarchy and gives you a numbered table of
contents (TOC). Read the TOC first, then fetch only the sections you need. This
is usually more accurate and much cheaper than reading the whole document.

## Workflow

1. **Index the document.** Call `index_document(path)`. It returns a `doc_id`
   and the TOC, one `section_id | heading` line per section, for example
   `2.1 | 1.1 Subsection A1`. The `section_id` is the part before `|`. The
   document's own numbering after `|` may differ from it.
2. **Plan from the TOC.** Decide which sections can contain the answer. Many
   questions can be answered from the TOC alone (for example "Does the report
   cover X?"). In that case answer without reading anything.
3. **Read selectively.** Call `read_section(doc_id, section_id)` for the
   sections you picked. A section includes all of its subsections, so read a
   parent to get a whole chapter, or a leaf to get one part. Long sections come
   in pages; pass `page=2`, `page=3`, ... to continue.
4. **Search when the TOC is not enough.** If the answer could be anywhere (a
   name, a number, a defined term), call `search_sections(doc_id, query)` and
   then read the matching sections.
5. **Answer with references.** Cite the section ids and headings you used, so
   the user can check them.

## Tips

- Section `0` holds text that comes before the first heading, such as a title
  page, an abstract or a contract preamble.
- For a very long TOC, call `get_toc(doc_id, max_depth=2)` first, then read
  deeper parts as needed.
- For contracts whose clauses are numbered list items, index with
  `include_list_items=true` so each clause becomes a section.
- Backends: PDFs without bookmarks need the Huridocs layout service (Docker),
  which SHED starts automatically the first time. That download is several GB,
  so tell the user before the first such run. PDFs with bookmarks, and
  Markdown, HTML and DOCX files, need nothing extra.
- Indexing is cached, so calling `index_document` again on the same file is cheap.
