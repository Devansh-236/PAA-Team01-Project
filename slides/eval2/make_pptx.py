# Build a .pptx of the Beamer deck for Google Slides: one full-slide image per page, speaker notes from
# Team01_Evaluation2_speaker_notes.md (presenter-only).
#   uv run --with python-pptx --with pypdf python slides/eval2/make_pptx.py
import os, re, subprocess, tempfile
from pptx import Presentation
from pptx.util import Emu
from pypdf import PdfReader

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "Team01_Evaluation2.pdf")
MD = os.path.join(HERE, "Team01_Evaluation2_speaker_notes.md")
OUT = os.path.join(HERE, "Team01_Evaluation2_with_notes.pptx")
TALK = 20
# appendix label -> PDF pages (1-based), matching the deck's appendix order
APX = {"index": [21], "A1": [22], "A2": [23], "A3": [24], "A4": [25], "A5": [26], "A6": [27], "A7": [28], "A8": [29], "A9": [30],
       "A10": [31], "A11": [32], "A12": [33], "A13": [34], "A14": [35, 36], "A15": [37], "A16–A18": [38, 39, 40], "A19": [41], "A20": [42]}


def plain(s):
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", s)
    return s.replace("`", "").replace("&nbsp;", " ")


def talk_notes(md):
    out = {}
    parts = re.split(r"\n## (\d+) · ", md)
    for k in range(1, len(parts), 2):
        n, body = int(parts[k]), parts[k + 1].split("\n---")[0]
        title, rest = body.split("\n", 1)
        out[n] = plain(f"{title}\n\n{rest.strip()}")
    return out


def appendix_notes(md):
    where = ", ".join(f"{k} = slide {v[0]}" + (f"–{v[-1]}" if len(v) > 1 else "") for k, v in APX.items() if k != "index")
    out = {21: "Appendix index. Find the question, then go to its backup slide by number (type the number and press Enter "
               f"while presenting): {where}."}
    sec = md.split("## Appendix: where to jump for each question", 1)[1]
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 3 or not cells[0].startswith("A") or cells[0].startswith("Backup"):
            continue
        key = cells[0].split(" ")[0]
        for p in APX.get(key, []):
            out[p] = plain(f"{cells[0]}\n\nJump here when asked: {cells[1]}\n\nSay: {cells[2]}")
    return out


def main():
    md = open(MD, encoding="utf-8").read()
    notes = {**talk_notes(md), **appendix_notes(md)}
    reader = PdfReader(PDF)
    pages = len(reader.pages)

    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)          # 16:9, 13.333 x 7.5 in
    blank = prs.slide_layouts[6]
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["pdftoppm", "-png", "-scale-to-x", "1920", "-scale-to-y", "1080", PDF, os.path.join(td, "s")], check=True)
        imgs = sorted(f for f in os.listdir(td) if f.endswith(".png"))
        assert len(imgs) == pages, (len(imgs), pages)
        for i, f in enumerate(imgs):
            s = prs.slides.add_slide(blank)
            s.shapes.add_picture(os.path.join(td, f), 0, 0, prs.slide_width, prs.slide_height)
            s.notes_slide.notes_text_frame.text = notes.get(i + 1, "")
    prs.core_properties.title = "Team01 Evaluation 2: Joules per Code Edit"
    prs.core_properties.author = "Team01"
    prs.core_properties.last_modified_by = "Team01"
    prs.save(OUT)
    missing = [i + 1 for i in range(pages) if not notes.get(i + 1)]
    print(f"wrote {os.path.relpath(OUT)}: {pages} slides, slides without notes: {missing}")


if __name__ == "__main__":
    main()
