// House style for the capstone paper: burgundy eyebrow headings, serif title, hairline tables.

#let burgundy = rgb("#84000d")
#let ink = rgb("#111518")
#let muted = rgb("#687279")
#let hairline = rgb("#dfe2e6")
#let panel = rgb("#f8f9fb")

#let caps(body, size: 7.5pt, fill: burgundy, tracking: 1.8pt) = text(
  size: size, fill: fill, weight: "bold", tracking: tracking, upper(body),
)

#let paper(title: "", eyebrow: "", organisation: "", context-label: "", footer: "", meta: (), abstract: none, body) = {
  set document(title: title, author: "Group 9")
  set page(
    paper: "a4",
    margin: (x: 23mm, top: 27mm, bottom: 25mm),
    header: {
      grid(columns: (1fr, auto), align: bottom, caps(organisation, tracking: 2.4pt),
        text(size: 7.5pt, fill: muted, context-label))
      v(-3pt)
      line(length: 100%, stroke: 1pt + burgundy)
    },
    footer: {
      line(length: 100%, stroke: .5pt + hairline)
      v(-4pt)
      grid(columns: (1fr, auto), text(size: 7.5pt, fill: muted, footer),
        text(size: 9pt, context counter(page).display()))
    },
  )
  set text(font: "Carlito", size: 10pt, fill: ink, lang: "en", region: "GB")
  set par(leading: .62em, spacing: .95em, justify: false)
  set list(marker: text(fill: burgundy, "▪"), indent: 2pt, body-indent: 8pt, spacing: .7em)
  set enum(numbering: n => text(fill: burgundy, weight: "bold", str(n)), body-indent: 8pt, spacing: .7em)
  set math.equation(numbering: "(1)")
  show link: set text(fill: burgundy)
  show ref: set text(fill: burgundy)

  set heading(numbering: "1.1")
  show heading.where(level: 1): it => block(above: 2em, below: 1em, sticky: true, {
    if it.numbering != none { caps(counter(heading).display(), size: 8.5pt); h(9pt) }
    caps(it.body, size: 8.5pt)
  })
  show heading.where(level: 2): it => block(above: 1.4em, below: .75em, sticky: true, {
    set text(size: 10.5pt, weight: "bold")
    if it.numbering != none { text(fill: burgundy, counter(heading).display()); h(7pt) }
    it.body
  })

  show raw: set text(font: "DejaVu Sans Mono", size: 7.6pt)
  show raw.where(block: false): set text(fill: burgundy)
  show raw.where(block: true): it => block(
    width: 100%, fill: panel, stroke: (left: 1.5pt + burgundy), inset: (x: 8pt, y: 7pt), it)

  set table(
    stroke: (_, y) => (bottom: if y == 0 { .75pt + ink } else { .5pt + hairline }),
    inset: (x: 4pt, y: 4.6pt),
    align: left,
  )
  show table: set text(size: 8.8pt)
  show table: set par(leading: .5em)
  show table.cell.where(y: 0): it => caps(it, size: 6.5pt, fill: muted, tracking: .7pt)
  show figure: set block(above: 1.5em, below: 1.5em)
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.caption: it => align(left, block(width: 100%, text(size: 8.8pt, {
    text(fill: burgundy, weight: "bold", [#it.supplement #context it.counter.display(it.numbering)])
    h(6pt)
    it.body
  })))
  set bibliography(style: "ieee", title: "References")
  show bibliography: set text(size: 8.8pt)

  // Title block
  caps(eyebrow)
  v(-2pt)
  text(font: "DejaVu Serif", size: 19pt, title)
  v(1pt)
  line(length: 100%, stroke: 1pt + burgundy)
  if meta.len() > 0 {
    v(2pt)
    grid(columns: (74pt, 1fr), row-gutter: 6pt,
      ..meta.map(((k, v)) => (text(fill: burgundy, weight: "bold", size: 9pt, k), text(size: 9pt, v))).flatten())
  }
  if abstract != none {
    block(width: 100%, fill: panel, stroke: (left: 1.5pt + burgundy), inset: 11pt, above: 1.4em, {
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
