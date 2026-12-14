// ScholarAgent Local — Academic Essay Typst Template
// UTF-8 & Vietnamese-safe typography with DejaVu Serif / Fira Sans fallback stack.
// Expects compilation with `--root <workspace_root>` so `../references.bib` and `../assets/...` resolve cleanly.

#set document(
  title: "{{TITLE}}",
  author: "{{AUTHOR}}",
)

#set page(
  paper: "a4",
  margin: (top: 2.5cm, bottom: 2.5cm, left: 2.5cm, right: 2.5cm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(
        font: ("Fira Sans", "DejaVu Sans", "Liberation Sans"),
        size: 8.5pt,
        fill: luma(105),
      )
      #h(1fr)
      {{HEADER_TITLE}}
    ]
  },
  footer: context [
    #set text(
      font: ("Fira Sans", "DejaVu Sans", "Liberation Sans"),
      size: 8.5pt,
      fill: luma(105),
    )
    #h(1fr)
    #counter(page).display("1 / 1", both: true)
    #h(1fr)
  ],
)

#set text(
  font: ("DejaVu Serif", "Liberation Serif", "Fira Sans", "DejaVu Sans"),
  size: 11pt,
  lang: "{{LANG}}",
  fill: rgb("#1e293b"),
)

#set par(
  justify: true,
  leading: 0.72em,
  first-line-indent: 0pt,
)
#show par: set block(spacing: 1.0em)

#set heading(numbering: none)
#show ref: it => {
  let el = it.element
  if el != none and el.func() == heading and el.numbering == none {
    link(el.location(), el.body)
  } else {
    it
  }
}
#show heading.where(level: 1): it => {
  set text(
    font: ("Fira Sans", "DejaVu Sans", "DejaVu Serif"),
    size: 13.5pt,
    weight: "bold",
    fill: rgb("#0f172a"),
  )
  block(above: 1.5em, below: 0.75em, breakable: false, it)
}
#show heading.where(level: 2): it => {
  set text(
    font: ("Fira Sans", "DejaVu Sans", "DejaVu Serif"),
    size: 11.8pt,
    weight: "bold",
    fill: rgb("#0f172a"),
  )
  block(above: 1.25em, below: 0.6em, breakable: false, it)
}
#show heading.where(level: 3): it => {
  set text(
    font: ("Fira Sans", "DejaVu Sans", "DejaVu Serif"),
    size: 11pt,
    weight: "semibold",
    fill: rgb("#1e293b"),
  )
  block(above: 1.0em, below: 0.5em, breakable: false, it)
}

#set list(indent: 1.2em, body-indent: 0.5em, spacing: 0.55em)
#set enum(indent: 1.2em, body-indent: 0.5em, spacing: 0.55em)

#set image(width: 80%)
#set figure(supplement: [{{FIGURE_SUPPLEMENT}}])
#show figure: set block(above: 1.2em, below: 1.2em, breakable: false)
#show figure.caption: set text(
  font: ("Fira Sans", "DejaVu Sans", "DejaVu Serif"),
  size: 9.5pt,
  style: "italic",
  fill: luma(75),
)

#show raw: set text(
  font: ("DejaVu Sans Mono", "Liberation Mono"),
  size: 9.5pt,
)
#show raw.where(block: true): it => block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.6pt + rgb("#cbd5e1"),
  inset: 9pt,
  radius: 3pt,
  it,
)

#show quote.where(block: true): it => block(
  width: 100%,
  inset: (left: 12pt, right: 8pt, top: 6pt, bottom: 6pt),
  stroke: (left: 2.5pt + rgb("#0f766e")),
  fill: rgb("#f8fafc"),
  it,
)

#align(center)[
  #block(below: 0.55em)[
    #text(
      font: ("Fira Sans", "DejaVu Sans", "DejaVu Serif"),
      size: 18pt,
      weight: "bold",
      fill: rgb("#0f172a"),
    )[{{DISPLAY_TITLE}}]
  ]
  {{SUBTITLE_BLOCK}}
  #block(below: 0.8em)[
    #text(
      font: ("Fira Sans", "DejaVu Sans"),
      size: 9.5pt,
      fill: luma(95),
    )[{{META_LINE}}]
  ]
  #line(length: 100%, stroke: 0.7pt + rgb("#cbd5e1"))
]

#v(0.7em)

{{BODY}}

#v(0.8em)
#bibliography(
  "../references.bib",
  title: "{{BIBLIOGRAPHY_TITLE}}",
  style: "{{BIBLIOGRAPHY_STYLE}}",
)
