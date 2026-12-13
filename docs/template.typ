// House style for the capstone paper: NUS blue and orange, one type family, hairline tables.

// Colours (NUS brand blue and orange, shared with the proposal and slides).
#let nus-blue = rgb("#003d7c")
#let nus-orange = rgb("#ef7c00")
#let ink = rgb("#1f242e")
#let muted = rgb("#5f6773")
#let hairline = rgb("#d5dce6")
#let panel = rgb("#f3f6fa")

// Type scale: every size in the paper is one of these.
#let size-small = 7.5pt   // running header, footer, table column labels
#let size-note = 9pt      // tables, captions, references, title metadata
#let size-body = 10pt
#let size-h2 = 11pt
#let size-h1 = 12pt
#let size-title = 20pt
#let sans = "Carlito"

#let caps(body, size: size-small, fill: nus-blue, tracking: 1.2pt) = text(
  size: size, fill: fill, weight: "bold", tracking: tracking, upper(body),
)

// Page geometry used by `fit-table`; keep in step with `set page` below.
#let margin-top = 27mm
#let margin-bottom = 25mm
#let margin-x = 22mm
#let min-split-room = 100pt  // split only if the caption, header and ~3 rows fit on this page
#let min-spill = 50pt        // never leave fewer than ~2 rows on the next page

#let fit-table(it) = context {
  let room = page.height - margin-bottom - here().position().y
  let width = page.width - 2 * margin-x
  // Measure the table plus caption; measuring `it` itself would re-enter this show rule.
  let height = measure(block(width: width, it.body)).height + 32pt
  let split = height > room and room >= min-split-room and height - room >= min-spill
  block(breakable: split, width: 100%, it)
}

#let paper(title: "", eyebrow: "", organisation: "", context-label: "", footer: "", meta: (), abstract: none, body) = {
  set document(title: title, author: "Group 9")
  set page(
    paper: "a4",
    margin: (x: margin-x, top: margin-top, bottom: margin-bottom),
    header: {
      grid(columns: (1fr, auto), align: bottom, caps(organisation),
        text(size: size-small, fill: muted, context-label))
      v(-3pt)
      line(length: 100%, stroke: 1pt + nus-orange)
    },
    footer: {
      line(length: 100%, stroke: .5pt + hairline)
      v(-4pt)
      grid(columns: (1fr, auto), text(size: size-small, fill: muted, footer),
        text(size: size-small, fill: muted, context counter(page).display()))
    },
  )
  set text(font: sans, size: size-body, fill: ink, lang: "en", region: "GB")
  set par(leading: .62em, spacing: 1em, justify: false)
  set list(marker: text(fill: nus-orange, "▪"), indent: 2pt, body-indent: 8pt, spacing: .7em)
  set enum(numbering: n => text(fill: nus-blue, weight: "bold", str(n)), body-indent: 8pt, spacing: .7em)
  set math.equation(numbering: "(1)")
  show link: set text(fill: nus-blue)
  show ref: set text(fill: nus-blue)

  set heading(numbering: "1.1")
  show heading.where(level: 1): it => block(above: 2em, below: 1em, sticky: true, {
    set text(size: size-h1, weight: "bold", fill: nus-blue)
    if it.numbering != none { counter(heading).display(); h(8pt) }
    it.body
    v(-6pt)
    line(length: 28pt, stroke: 1.5pt + nus-orange)
  })
  show heading.where(level: 2): it => block(above: 1.4em, below: .75em, sticky: true, {
    set text(size: size-h2, weight: "bold", fill: ink)
    if it.numbering != none { text(fill: nus-blue, counter(heading).display()); h(7pt) }
    it.body
  })

  show raw: set text(font: "DejaVu Sans Mono", size: 8pt)
  show raw.where(block: false): set text(fill: nus-blue)
  show raw.where(block: true): it => block(
    width: 100%, fill: panel, stroke: (left: 1.5pt + nus-blue), inset: (x: 8pt, y: 7pt), it)

  // Tables: one size and one row height everywhere. Each table stays directly after the text
  // that introduces it (see `fit-table`): whole if it fits, split with a repeated header if it
  // is long and there is room for several rows, otherwise moved whole to the next page.
  set table(
    stroke: (_, y) => (bottom: if y == 0 { 1pt + nus-blue } else { .5pt + hairline }),
    fill: (_, y) => if y > 0 and calc.even(y) { panel },
    inset: (x: 5pt, y: 4.4pt),
    align: left,
  )
  show table: set text(size: size-note)
  show table: set par(leading: .5em, justify: false)
  show table.cell.where(y: 0): it => caps(it, fill: nus-blue, tracking: .5pt)
  show figure: set block(above: 1.5em, below: 1.5em)
  show figure.where(kind: table): set block(breakable: true)
  show figure.where(kind: table): fit-table
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.caption: it => align(left, block(width: 100%, sticky: true, text(size: size-note, {
    text(fill: nus-blue, weight: "bold", [#it.supplement #context it.counter.display(it.numbering)])
    h(6pt)
    it.body
  })))
  set bibliography(style: "ieee", title: "References")
  show bibliography: set text(size: size-note)

  // Title block
  caps(eyebrow, fill: nus-orange)
  v(-2pt)
  text(font: sans, size: size-title, weight: "bold", fill: nus-blue, title)
  v(1pt)
  line(length: 100%, stroke: 1pt + nus-orange)
  if meta.len() > 0 {
    v(2pt)
    grid(columns: (74pt, 1fr), row-gutter: 6pt,
      ..meta.map(((k, v)) => (text(fill: nus-blue, weight: "bold", size: size-note, k), text(size: size-note, v))).flatten())
  }
  if abstract != none {
    block(width: 100%, fill: panel, stroke: (left: 1.5pt + nus-blue), inset: 11pt, above: 1.4em, {
      caps("Abstract")
      parbreak()
      abstract
    })
  }
  body
}

// ---- Tables generated from result files, so rebuilding the paper picks up new results ----

#let fixed(x, digits) = {
  let s = str(calc.round(calc.abs(x), digits: digits))
  if digits > 0 {
    if not s.contains(".") { s += "." }
    while s.split(".").at(1).len() < digits { s += "0" }
  }
  if x < 0 { "−" + s } else { s }
}

// Turn **bold**, `code` and plain Markdown cells into content.
#let md-cell(s, digits: none) = {
  let t = s.trim()
  if t == "0.000" { t = "< 0.001" } // only p-values round to zero in the reports
  if digits != none and t.match(regex("^\d+\.\d+$")) != none { t = fixed(float(t), digits) }
  if t.starts-with("**") and t.ends-with("**") { strong(t.slice(2, -2)) }
  else if t.starts-with("`") and t.ends-with("`") { raw(t.slice(1, -1)) }
  else { t.replace(regex("^-(\d)"), m => "−" + m.captures.at(0)) }
}

#let result-table(header, rows, widths: none, bold: ()) = table(
  columns: if widths != none { widths } else { (1fr,) + (auto,) * (header.len() - 1) },
  align: (x, _) => if x == 0 { left } else { right },
  table.header(..header),
  ..rows.enumerate().map(((i, r)) => r.map(c => if i in bold { strong(c) } else { c })).flatten(),
)

// The first Markdown table after the line starting with `after` in a report.
#let report-table(path, after: "", cols: none, header: none, widths: none, digits: none) = {
  let lines = read(path).split("\n")
  let start = lines.position(l => l.starts-with(after))
  assert(start != none, message: "'" + after + "' not found in " + path)
  let tail = lines.slice(start)
  tail = tail.slice(tail.position(l => l.starts-with("|")))
  let end = tail.position(l => not l.starts-with("|"))
  if end != none { tail = tail.slice(0, end) }
  let cells = tail.map(l => l.trim().trim("|").split("|"))
  let pick = r => if cols == none { r } else { cols.map(c => r.at(c)) }
  result-table(
    if header != none { header } else { pick(cells.at(0)).map(md-cell) },
    cells.slice(2).map(r => pick(r).map(c => md-cell(c, digits: digits))),
    widths: widths,
  )
}

#let model-names = (
  hist_avg: "Historical average", last_month: "Last month repeats", ewma: "EWMA", garch: "GARCH(1,1)",
  har_stock: "HAR (per stock)", har: "HAR (pooled)", xgboost_stock: "XGBoost (stock)",
  xgboost_stock_sti: "XGBoost (stock + STI)", xgboost: "XGBoost (stock + STI + US)",
  xgboost_crypto: "XGBoost (+ crypto)", walkforward_har: "HAR, walk-forward",
  walkforward_har_best: "HAR, walk-forward from 2000", walkforward_xgboost_stock: "XGBoost (stock), walk-forward",
  walkforward_xgboost_best: "XGBoost (all), walk-forward from 2008", buy_and_hold: "Buy and hold",
)
