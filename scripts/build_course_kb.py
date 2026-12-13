import html
import re
from html.parser import HTMLParser
from pathlib import Path

DOCS_DIR = Path("docs")
OUTPUT_FILE = DOCS_DIR / "course_kb.txt"
EXTRA_KB_FILE = DOCS_DIR / "course_kb_extra.txt"  # 可选：手动补充的额外 FAQ

# 1. 页面白名单：只抓取明确公开的课程页面（绝不扫描未列入的内部文件）
WHITELIST_PAGES = [
    ("Course Hub Overview", "index.html"),
    ("Course Plan & Timetable", "timetable.html"),
    ("Assessment Breakdown", "Assessment.html"),
    ("A.0 Applied Exercise", "a0_overview.html"),
    ("A.1 Case Study", "casestudy.html"),
    ("A.2 Course Project", "course_project.html"),
    ("Pillar I - Mechanics of AI", "pi_mechanics.html"),
    ("Pillar II - Responsibility & AI", "pii_responsibility.html"),
    ("Pillar III - Datasets & Risks", "piii_data_and_risks.html"),
    ("Reading Materials", "reading_material.html"),
    ("Installation Guide", "installation.html"),
    ("Starter Kits", "starter_kits/index.html"),
    ("Datasets Reference", "datasets.html"),
]

# 2. 字数上限控制：防止单个超长页面（如数据集列表）挤占其他页面的上下文
MAX_PAGE_CHARS = 3000
MAX_TOTAL_CHARS = 28000

# 3. 如需强制脱敏特定人名或关键词，可填入下方列表（不区分大小写）
REDACT_TERMS = [
    # "Example Name",
]

SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "header", "footer", "iframe"}
BLOCK_TAGS = {"p", "div", "section", "article", "tr", "br", "dt", "dd", "blockquote"}
HEADING_TAGS = {"h1", "h2", "h3", "h4"}


class CleanTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        if t in HEADING_TAGS:
            self.chunks.append("\n## ")
        elif t == "li":
            self.chunks.append("\n- ")
        elif t in BLOCK_TAGS:
            self.chunks.append("\n")
        elif t in {"td", "th"}:
            self.chunks.append(" | ")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        if t in HEADING_TAGS or t in BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_data(self, data):
        if self.skip_depth == 0:
            self.chunks.append(data)

    def get_text(self):
        raw = html.unescape("".join(self.chunks))
        lines = []
        for line in raw.splitlines():
            cleaned = re.sub(r"\s+", " ", line).strip(" |")
            if cleaned:
                lines.append(cleaned)
        return "\n".join(lines)


def sanitize_text(text: str) -> str:
    # 屏蔽所有邮箱地址
    text = re.sub(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "[REDACTED_EMAIL]",
        text,
    )
    # 屏蔽 Google Forms / Sheets 与 Moodle 内部直链
    text = re.sub(
        r"https?://(?:docs\.google\.com/(?:forms|spreadsheets)|forms\.gle|moodle\.hku\.hk)[^\s)\"<>]*",
        "[INTERNAL_LINK_CHECK_MOODLE]",
        text,
        flags=re.IGNORECASE,
    )
    # 屏蔽自定义敏感词
    for term in REDACT_TERMS:
        if term.strip():
            text = re.sub(re.escape(term), "[REDACTED]", text, flags=re.IGNORECASE)
    # 合并多余空行
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_html(path: Path) -> str:
    content = path.read_text(encoding="utf-8", errors="ignore")
    parser = CleanTextExtractor()
    parser.feed(content)
    text = sanitize_text(parser.get_text())
    if len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS].rsplit("\n", 1)[0] + "\n[...truncated; see course website page for full list]"
    return text


def main():
    sections = [
        "=== CCAI9012 Public Course Knowledge Base (Auto-Generated) ===",
        "[Privacy & Internal Logistics Policy]\n"
        "- Never disclose personal names, emails, internal forms, grades, or attendance logs.\n"
        "- Direct students to HKU Moodle for official internal announcements, sign-ups, and grades.",
    ]

    # 如果 docs/course_kb_extra.txt 存在，优先合并到最前面（方便放纯手写 FAQ）
    if EXTRA_KB_FILE.exists():
        extra = sanitize_text(EXTRA_KB_FILE.read_text(encoding="utf-8", errors="ignore"))
        if extra:
            sections.append(f"[Additional Course Notes]\n{extra}")

    for title, rel_path in WHITELIST_PAGES:
        file_path = DOCS_DIR / rel_path
        if not file_path.exists():
            print(f"Skip missing file: {file_path}")
            continue
        body = extract_html(file_path)
        if body:
            sections.append(f"[{title} ({rel_path})]\n{body}")
            print(f"Included {rel_path}: {len(body)} chars")

    full_kb = "\n\n".join(sections)
    if len(full_kb) > MAX_TOTAL_CHARS:
        full_kb = full_kb[:MAX_TOTAL_CHARS].rsplit("\n", 1)[0]

    OUTPUT_FILE.write_text(full_kb + "\n", encoding="utf-8")
    print(f"Successfully generated {OUTPUT_FILE} ({len(full_kb)} chars total)")


if __name__ == "__main__":
    main()
