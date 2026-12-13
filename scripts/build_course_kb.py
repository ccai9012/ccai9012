import html
import re
from html.parser import HTMLParser
from pathlib import Path

DOCS_DIR = Path("docs")
OUTPUT_FILE = DOCS_DIR / "course_kb.txt"
EXTRA_KB_FILE = DOCS_DIR / "course_kb_extra.txt"

# (标题, 相对路径, 单页字符上限)
WHITELIST_PAGES = [
    ("Course Hub Overview", "index.html", 1200),
    ("Course Plan & Timetable", "timetable.html", 1800),
    ("Assessment Breakdown", "Assessment.html", 2200),
    ("A.0 Applied Exercise", "a0_overview.html", 3400),
    ("A.1 Case Study", "casestudy.html", 3800),
    ("A.2 Course Project", "course_project.html", 3800),
    ("Pillar I - Mechanics of AI", "pi_mechanics.html", 2400),
    ("Pillar II - Responsibility & AI", "pii_responsibility.html", 1800),
    ("Pillar III - Datasets & Risks", "piii_data_and_risks.html", 2600),
    ("Reading Materials", "reading_material.html", 2200),
    ("Installation Guide (Summary)", "installation.html", 600),
    ("Starter Kits", "starter_kits/index.html", 1800),
    ("Datasets Reference", "datasets.html", 1800),
]

MAX_TOTAL_CHARS = 29000
REDACT_TERMS = []

SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "header", "footer", "iframe"}
BLOCK_TAGS = {"p", "div", "section", "article", "br", "dt", "dd", "blockquote"}
HEADING_TAGS = {"h1", "h2", "h3", "h4"}


class CleanTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.in_row = False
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
        elif t == "tr":
            self.in_row = True
            self.chunks.append("\n| ")
        elif t in BLOCK_TAGS and not self.in_row:
            self.chunks.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        if t == "tr":
            self.in_row = False
            self.chunks.append("\n")
        elif t in {"td", "th"}:
            self.chunks.append(" | ")
        elif (t in HEADING_TAGS or t in BLOCK_TAGS) and not self.in_row:
            self.chunks.append("\n")

    def handle_data(self, data):
        if self.skip_depth == 0:
            cleaned = re.sub(r"\s+", " ", data) if self.in_row else data
            self.chunks.append(cleaned)

    def get_text(self):
        raw = html.unescape("".join(self.chunks))
        lines = []
        for line in raw.splitlines():
            cleaned = re.sub(r"[ \t]+", " ", line).strip()
            if cleaned in {"|", "-", "—"}:
                continue
            lines.append(cleaned)
        return "\n".join(lines)


def sanitize_text(text: str, rel_path: str = "") -> str:
    # 1. 剔除临时展示教室公告与学期内部提醒区块
    text = re.sub(
        r"##\s*Final project presentation venues[\s\S]*?(?=\n##\s+|$)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    if rel_path == "index.html":
        text = re.sub(
            r"⚠️\s*Coursework Reminder[\s\S]*$",
            "",
            text,
        )

    # 2. 清理无 URL 的裸占位符（防止模型原样复读 "[link]"）
    text = re.sub(r"\s*\[(?:link|here)\]\.?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"Source Article:\s*\|\s*File Upload:", "", text, flags=re.IGNORECASE)

    # 3. 屏蔽邮箱与内部表单链接
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[REDACTED_EMAIL]", text)
    text = re.sub(
        r"https?://(?:docs\.google\.com/(?:forms|spreadsheets)|forms\.gle|moodle\.hku\.hk)[^\s)\"<>]*",
        "[CHECK_HKU_MOODLE]",
        text,
        flags=re.IGNORECASE,
    )
    for term in REDACT_TERMS:
        if term.strip():
            text = re.sub(re.escape(term), "[REDACTED]", text, flags=re.IGNORECASE)

    # 4. 统一替换 em-dash，避免带偏 Chatbot 风格约束
    text = text.replace("—", " - ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_html(path: Path, rel_path: str, max_chars: int) -> str:
    content = path.read_text(encoding="utf-8", errors="ignore")
    parser = CleanTextExtractor()
    parser.feed(content)
    text = sanitize_text(parser.get_text(), rel_path=rel_path)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0] + "\n[...see full page in Course Pages menu]"
    return text


def main():
    sections = [
        "=== CCAI9012 Public Course Knowledge Base (Auto-Generated) ===",
        "[Privacy & Internal Logistics Policy]\n"
        "- Never disclose personal names, emails, internal forms, grades, or attendance logs.\n"
        "- Direct students to HKU Moodle for official internal announcements, sign-ups, deadlines, and grades.",
    ]

    if EXTRA_KB_FILE.exists():
        extra = sanitize_text(EXTRA_KB_FILE.read_text(encoding="utf-8", errors="ignore"))
        if extra:
            sections.append(extra)

    for title, rel_path, limit in WHITELIST_PAGES:
        file_path = DOCS_DIR / rel_path
        if not file_path.exists():
            print(f"SKIP (not found): {file_path}")
            continue
        body = extract_html(file_path, rel_path, limit)
        if body:
            sections.append(f"[{title} ({rel_path})]\n{body}")
            print(f"OK {rel_path}: {len(body)} chars (limit {limit})")

    full_kb = "\n\n".join(sections)
    if len(full_kb) > MAX_TOTAL_CHARS:
        full_kb = full_kb[:MAX_TOTAL_CHARS].rsplit("\n", 1)[0]

    OUTPUT_FILE.write_text(full_kb + "\n", encoding="utf-8")
    print(f"Generated {OUTPUT_FILE}: {len(full_kb)} chars total")


if __name__ == "__main__":
    main()
