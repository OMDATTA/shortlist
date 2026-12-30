"""Generate small non-personal browser upload fixtures."""
from pathlib import Path
from docx import Document
from reportlab.pdfgen.canvas import Canvas
import textwrap

folder = Path("tests/generated")
folder.mkdir(exist_ok=True)
text = ("Recent graduate seeking a first job. I worked on a team of four in a university academic project. "
        "I prepared meeting minutes, arranged appointments, and presented findings at our annual student conference. "
        "I have never used Python, SQL, Tableau or Excel.")
pdf = Canvas(str(folder / "demo.pdf"))
for i, line in enumerate(textwrap.wrap(text, 75)):
    pdf.drawString(50, 760-18*i, line)
pdf.save()
doc = Document()
doc.add_paragraph(text)
doc.save(folder / "demo.docx")
for ext in ("txt", "md"):
    (folder / f"demo.{ext}").write_text(text)
(folder / "broken.pdf").write_text("invalid")
