# Documentation

| File | Contents |
|---|---|
| [paper.pdf](paper.pdf) | Research paper: data, methods, results, limitations, data dictionary |
| [setup.md](setup.md) | Commands to reproduce the research, deploy and test |
| [paper.typ](paper.typ), [template.typ](template.typ), [references.bib](references.bib) | Paper source, styling and references |

## Build the paper

Install [Typst](https://typst.app) (`brew install typst` or `winget install Typst.Typst`), then run from the repository root:

```bash
typst compile --root . --font-path docs/fonts docs/paper.typ
```

Most result tables and both figures are read from `data/reports/` and `engine/out/` at build time, so they update
after a rerun. Numbers in the text, the split, training-window and data-limitation tables, and the abstract are
typed by hand: check them whenever results change.
