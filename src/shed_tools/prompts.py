"""The text SHED's MCP server shows the agent, read from the Claude Code skill (SKILL.md).

SKILL.md is the only place this text is written, so the MCP server and the skill always say the
same thing. Its layout is part of the contract:

    ---front matter---
    # Title
    intro paragraph                       -> server instructions
    ## Workflow                           -> server instructions
    ## Tools
    ### `tool_name(args...)`               -> description of that tool
    description paragraph(s)
    - `arg`: description                  -> description of that argument
    ## Reading the TOC                    -> server instructions (TOC_INSTRUCTIONS)

The wheel ships a copy of plugin/skills/shed/SKILL.md as shed_tools/SKILL.md (see pyproject.toml);
in a source checkout the plugin's file is read directly.
"""
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_PACKAGED = Path(__file__).with_name("SKILL.md")
_CHECKOUT = Path(__file__).resolve().parents[2] / "plugin" / "skills" / "shed" / "SKILL.md"
TOOLS_HEADING = "Tools"
TOC_HEADING = "Reading the TOC"


def skill_path() -> Path:
    # Prefer the plugin's file in a source checkout, so edits to it take effect without a rebuild.
    return _CHECKOUT if _CHECKOUT.exists() else _PACKAGED


def _unwrap(text: str) -> str:
    """Join hard-wrapped lines into one line per paragraph."""
    return "\n\n".join(" ".join(p.split()) for p in re.split(r"\n\s*\n", text.strip()) if p.strip())


def _sections(body: str) -> Tuple[str, List[Tuple[str, str]]]:
    """(text before the first "## ", [(heading, text), ...])."""
    parts = re.split(r"^## +(.+?) *$", body, flags=re.M)
    return parts[0], [(parts[i].strip(), parts[i + 1].strip()) for i in range(1, len(parts), 2)]


def _tools(text: str) -> Dict[str, Dict]:
    tools = {}
    parts = re.split(r"^### +`([A-Za-z_][A-Za-z0-9_]*)\(.*?\)` *$", text, flags=re.M)
    for i in range(1, len(parts), 2):
        block = parts[i + 1]
        m = re.search(r"^- `", block, flags=re.M)
        desc, bullets = (block[:m.start()], block[m.start():]) if m else (block, "")
        args = {}
        for b in re.split(r"^- ", bullets, flags=re.M):
            am = re.match(r"`([A-Za-z_][A-Za-z0-9_]*)`: *(.*)", b, flags=re.S)
            if am:
                args[am.group(1)] = " ".join(am.group(2).split())
        tools[parts[i]] = {"description": _unwrap(desc), "args": args}
    return tools


def load(path: Optional[Path] = None) -> Tuple[str, str, Dict[str, Dict]]:
    """(server instructions, TOC instructions, {tool: {"description", "args"}}) from SKILL.md."""
    text = (path or skill_path()).read_text(encoding="utf-8")
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)  # front matter
    text = re.sub(r"\A\s*# .*\n", "", text)                     # title
    intro, sections = _sections(text)
    kept = [intro.strip()] + [f"## {h}\n\n{t}" for h, t in sections if h != TOOLS_HEADING]
    by_heading = dict(sections)
    return ("\n\n".join(k for k in kept if k), by_heading.get(TOC_HEADING, ""),
            _tools(by_heading.get(TOOLS_HEADING, "")))


MCP_INSTRUCTIONS, TOC_INSTRUCTIONS, TOOLS = load()


def tool_description(tool: str) -> str:
    return TOOLS[tool]["description"]


def arg_description(tool: str, arg: str) -> str:
    return TOOLS[tool]["args"][arg]


SECTION_ID_DESCRIPTION = arg_description("read_section", "section_id")
