# MineSense: submission documents

PAI-104 Deep Learning, Group 10.

| File | What it is | Size |
|---|---|---|
| `MineSense_Project_Report.docx` / `.pdf` | Full project report (cover, certificate, declaration, acknowledgement, abstract, contents, lists of figures and tables, chapters 1–9, references, appendix) | 35 pages |
| `MineSense_Presentation.pptx` | Presentation with speaker notes and target times (7 min 40 s of talk + 2 min live demo) | 11 slides |
| `viva_notes.md` | The 15 most likely viva questions with short answers | – |
| `MineSense_App_Guide.docx` / `.pdf` | Plain-language guide to every page of the app, with annotated screenshots and a 2-minute demo cheat sheet | 13 pages |

## To fill in by hand before submitting

- Report, cover page: **Submitted to: ____** (and check the date, currently "November 2026").
- Report, Certificate page: the supervisor's name, designation, signature and date (the page is marked as a placeholder).
- Report, Declaration page: each member's signature and the date.
- Report, Acknowledgement: optionally name the course instructor.

## Where the numbers come from

Every number in these documents is filled from `results/` by the build scripts in `build/`, using the same values as `README.md` and the IEEE report (`minesense.numbers`). The tables reuse the IEEE report's own table generators. A builder refuses to write its file if any text contains a number typed by hand that is not a documented constant (for example 5 folds, 12 heights, or slide timings).

## Rebuilding

```bash
pip install python-docx python-pptx "qrcode[pil]" pymupdf     # LibreOffice must be installed
python deliverables/build/build_all.py
```

Screenshots (`build/assets/screens/`) are taken from the running app with Playwright:

```bash
streamlit run app/streamlit_app.py --server.port 8599 --theme.base light
python deliverables/build/screenshots.py
```

LibreOffice fills in the table of contents, the lists of figures and tables, and the page numbers, then exports the PDF from the same document, so the `.docx` and `.pdf` match. Word refreshes these fields when the `.docx` is opened.
