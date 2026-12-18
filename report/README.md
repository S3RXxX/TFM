# Report

Thesis manuscript (LaTeX, `report` class, biblatex + biber).

## Build

From this folder:

```bash
latexmk main.tex        # output: build/main.pdf
latexmk -c              # remove auxiliary files
```

The project also compiles on Overleaf (upload the `report/` folder and set
`main.tex` as the main document).

## Structure

```
main.tex            # document skeleton: includes everything below, in order
metadata.tex        # title, author, supervisor, degree: edit here
preamble.tex        # packages and settings
macros.tex          # mathematical notation (define symbols once, here)
frontmatter/        # title page, abstract, acknowledgements, abbreviations
chapters/NN_name/   # one folder per chapter:
    chapter.tex     #   \chapter{...} + \input of its sections, in order
    <section>.tex   #   one file per section
appendices/x_name/  # same layout as chapters
bib/references.bib  # bibliography
figures/            # figures (\includegraphics looks here)
```

- Add a section: create `<section>.tex` in the chapter folder and add an
  `\input{...}` line to that chapter's `chapter.tex`.
- Compile a single chapter while writing: uncomment `\includeonly{...}` in
  `main.tex`.
- Labels follow `ch:<chapter>`, `app:<appendix>` and `sec:<chapter>:<section>`;
  reference them with `\cref{...}`.
- Leave notes with `\todo{...}`.
