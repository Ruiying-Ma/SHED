"""Generate examples/report.pdf, a short fictional report used in the README."""
from pathlib import Path

import fitz

LOREM = {
    "intro": "The city of Riverside plans to replace its oldest water mains over the next ten years. "
             "This report summarizes the condition survey of the network and recommends a schedule.",
    "data": "Inspectors surveyed 412 km of pipe between March and August 2025. Each segment was rated "
            "from 1 (new) to 5 (failing) based on material, age and leak history.",
    "model": "We ranked segments by expected failures per year, estimated from the leak history of "
             "similar pipes, and weighted the ranking by the number of customers each segment serves.",
    "cost": "Replacing all segments rated 4 or 5 costs an estimated 86 million dollars, or about "
            "8.6 million dollars per year over ten years.",
    "risk": "Cast iron mains installed before 1960 account for 71 percent of the leaks recorded "
            "since 2015, although they make up only 23 percent of the network.",
    "rec": "We recommend replacing the 38 km of cast iron mains rated 5 within the first three years, "
           "and the remaining segments rated 4 in years four to ten.",
}

SECTIONS = [
    ("title", "Water Main Replacement Plan"),
    ("h1", "1 Introduction"), ("p", LOREM["intro"]),
    ("h1", "2 Condition Survey"),
    ("h2", "2.1 Data Collection"), ("p", LOREM["data"]),
    ("h2", "2.2 Risk Model"), ("p", LOREM["model"]),
    ("h1", "3 Findings"),
    ("h2", "3.1 Cost"), ("p", LOREM["cost"]),
    ("h2", "3.2 Highest-Risk Pipes"), ("p", LOREM["risk"]),
    ("h1", "4 Recommendations"), ("p", LOREM["rec"]),
]
STYLE = {"title": ("hebo", 20), "h1": ("hebo", 15), "h2": ("heit", 12), "p": ("helv", 10.5)}


def main(out=Path(__file__).with_name("report.pdf")):
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for kind, text in SECTIONS:
        font, size = STYLE[kind]
        if y > page.rect.height - 120:
            page, y = doc.new_page(), 72
        if kind == "p":
            rect = fitz.Rect(72, y, page.rect.width - 72, y + 80)
            assert page.insert_textbox(rect, text, fontname=font, fontsize=size) >= 0
            y += 70
        else:
            width = fitz.get_text_length(text, fontname=font, fontsize=size)
            x = (page.rect.width - width) / 2 if kind == "title" else 72
            y += 12 if kind != "title" else 0
            page.insert_text((x, y + size), text, fontname=font, fontsize=size)
            y += size + 14
    doc.save(out)
    print(out)


if __name__ == "__main__":
    main()
