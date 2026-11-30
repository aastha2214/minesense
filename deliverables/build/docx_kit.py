"""Small python-docx toolkit: styles, inline **bold**/*italic*, numbered captions
(SEQ fields), table of contents / lists of figures and tables (TOC fields),
figures, tables and page-number footers. LibreOffice fills the fields when
common.finalize_docx() runs."""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ACCENT = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x5E, 0x6A)


def new_document(body_font="Times New Roman", body_size=12, head_font="Arial",
                 line_spacing=1.15) -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)        # A4
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(1))
    st = doc.styles
    normal = st["Normal"]
    normal.font.name = body_font
    normal.font.size = Pt(body_size)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), body_font)
    pf = normal.paragraph_format
    pf.space_after = Pt(6)
    pf.line_spacing = line_spacing
    for level, size, before, after in ((1, 16, 18, 10), (2, 13, 12, 6), (3, 12, 10, 4)):
        h = st[f"Heading {level}"]
        h.font.name = head_font
        h.element.rPr.rFonts.set(qn("w:eastAsia"), head_font)
        h.element.rPr.rFonts.set(qn("w:ascii"), head_font)
        h.element.rPr.rFonts.set(qn("w:hAnsi"), head_font)
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.italic = False
        h.font.color.rgb = ACCENT
        h.paragraph_format.space_before = Pt(before)
        h.paragraph_format.space_after = Pt(after)
        h.paragraph_format.keep_with_next = True
    cap = st["Caption"]
    cap.font.name = body_font
    cap.font.size = Pt(max(body_size - 1.5, 9.5))
    cap.font.bold = False
    cap.font.italic = False
    cap.font.color.rgb = GREY
    cap.paragraph_format.space_after = Pt(10)
    t = st["Title"]
    t.font.name = head_font
    t.font.size = Pt(16)
    t.font.bold = True
    t.font.color.rgb = ACCENT
    t.element.rPr.rFonts.set(qn("w:ascii"), head_font)
    t.element.rPr.rFonts.set(qn("w:hAnsi"), head_font)
    # compact entries in the table of contents and the lists of figures/tables
    from docx.enum.style import WD_STYLE_TYPE
    for name, indent in (("toc 1", 0), ("toc 2", 14), ("table of figures", 0)):
        try:
            sty = st[name]
        except KeyError:
            sty = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        sty.base_style = normal
        sty.font.size = Pt(body_size - 1)
        sty.paragraph_format.space_after = Pt(2)
        sty.paragraph_format.space_before = Pt(0)
        sty.paragraph_format.line_spacing = 1.0
        sty.paragraph_format.left_indent = Pt(indent)
    # Word refreshes the contents and caption numbers when the file is opened
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    doc.settings.element.append(upd)
    return doc


# ------------------------------------------------------------------------ inline text
_INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*)")


def add_runs(par, text: str, size=None, color=None, bold=None):
    for part in _INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = par.add_run(part[1:-1])
            run.italic = True
        else:
            run = par.add_run(part)
        if size:
            run.font.size = Pt(size)
        if color is not None:
            run.font.color.rgb = color
        if bold is not None and not run.bold:
            run.bold = bold
    return par


def para(doc, text="", style=None, align=None, size=None, color=None, bold=None,
         space_after=None, keep_next=False):
    p = doc.add_paragraph(style=style)
    add_runs(p, text, size=size, color=color, bold=bold)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "right":
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if keep_next:
        p.paragraph_format.keep_with_next = True
    return p


def bullets(doc, items, style="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        add_runs(p, it)
        p.paragraph_format.space_after = Pt(3)


def numbered(doc, items):
    """Numbered steps that always start at 1 (no continued list numbering)."""
    for i, it in enumerate(items, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Pt(22)
        p.paragraph_format.first_line_indent = Pt(-16)
        p.paragraph_format.space_after = Pt(2)
        add_runs(p, f"**{i}.** {it}")


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ----------------------------------------------------------------------------- fields
def field(par, instr: str, placeholder: str = ""):
    def fld(kind):
        r = par.add_run()
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), kind)
        r._r.append(e)
    fld("begin")
    r = par.add_run()
    t = OxmlElement("w:instrText")
    t.set(qn("xml:space"), "preserve")
    t.text = f" {instr} "
    r._r.append(t)
    fld("separate")
    par.add_run(placeholder)
    fld("end")


def toc(doc, kind="contents"):
    p = doc.add_paragraph()
    if kind == "contents":
        field(p, 'TOC \\o "1-2" \\h \\z \\u', "Contents (updated when the document is built)")
    else:
        field(p, f'TOC \\h \\z \\c "{kind}"', f"List of {kind.lower()}s")


class Captions:
    """Numbered captions. `label` keys let the text refer to 'Figure 3' before or
    after the figure: build the document twice, the first pass records numbers."""

    def __init__(self, known=None):
        self.count = {"Figure": 0, "Table": 0}
        self.numbers = dict(known or {})

    def ref(self, label: str) -> str:
        kind, _ = label.split(":")
        n = self.numbers.get(label)
        return f"{'Figure' if kind == 'fig' else 'Table'} {n if n else '?'}"

    def add(self, doc, kind: str, text: str, label: str | None = None):
        self.count[kind] += 1
        if label:
            self.numbers[label] = self.count[kind]
        p = doc.add_paragraph(style="Caption")
        r = p.add_run(f"{kind} ")
        r.bold = True
        field(p, f"SEQ {kind} \\* ARABIC", str(self.count[kind]))
        p.runs[-1].bold = True
        r2 = p.add_run(". ")
        r2.bold = True
        add_runs(p, text)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if kind == "Table":
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_after = Pt(4)
        return p


def figure(doc, caps: Captions, path: Path, caption: str, width_in=6.2, label=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width_in))
    caps.add(doc, "Figure", caption, label)


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(doc, caps: Captions, header, rows, caption, widths_in, font_size=9.5, label=None,
          bold_first_col=False, highlight_rows=(), center=True):
    """center=False left-aligns all columns (for tables of text)."""
    caps.add(doc, "Table", caption, label)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, w in enumerate(widths_in):          # grid widths (LibreOffice reads these)
        t.columns[i].width = Inches(w)
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        add_runs(c.paragraphs[0], h, size=font_size, bold=True)
        _shade(c, "DCE4EE")
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], str(v), size=font_size,
                     bold=(bold_first_col and i == 0) or ri in highlight_rows or None)
            if ri in highlight_rows:
                _shade(cells[i], "EEF3F8")
    for row in t.rows:
        # repeat header row, keep rows together
        for i, w in enumerate(widths_in):
            row.cells[i].width = Inches(w)
            for p in row.cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.line_spacing = 1.0
                if i > 0 and center:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    # short tables stay on one page: rows can't split and each row keeps with the next
    for ri, row in enumerate(t.rows):
        tr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        cs.set(qn("w:val"), "true")
        tr.append(cs)
        if len(t.rows) <= 14 and ri < len(t.rows) - 1:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
    trPr = t.rows[0]._tr.get_or_add_trPr()
    hdr = OxmlElement("w:tblHeader")
    hdr.set(qn("w:val"), "true")
    trPr.append(hdr)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


# ------------------------------------------------------------------------- sections
def page_numbers(section, fmt="decimal", start=1, show=True):
    """Footer with a centred PAGE field; fmt 'lowerRoman' or 'decimal'."""
    section.footer.is_linked_to_previous = False
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    if show:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field(p, "PAGE", "1")
        for r in p.runs:
            r.font.size = Pt(10)


def new_section(doc):
    return doc.add_section(WD_SECTION.NEW_PAGE)
