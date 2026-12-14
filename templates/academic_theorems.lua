-- Pandoc Lua filter for ScholarAgent Local
-- Bridges Academic Markdown fenced theorem divs, cross-references (@sec-/@fig-/@tbl-/@thm-),
-- and citations across LaTeX (XeLaTeX/BibLaTeX), Typst, and DOCX outputs.

local THEOREM_ENVS = {
  theorem = { en = "Theorem", vi = "Định lý" },
  lemma = { en = "Lemma", vi = "Bổ đề" },
  definition = { en = "Definition", vi = "Định nghĩa" },
  corollary = { en = "Corollary", vi = "Hệ quả" },
  proof = { en = "Proof", vi = "Chứng minh" },
}

local is_vietnamese = false

local function is_cross_ref_id(id)
  if not id or id == "" then
    return false
  end
  return id:match("^sec%-") ~= nil
    or id:match("^fig%-") ~= nil
    or id:match("^tbl%-") ~= nil
    or id:match("^thm%-") ~= nil
end

local function find_theorem_class(classes)
  for _, cls in ipairs(classes) do
    local lower = cls:lower()
    if THEOREM_ENVS[lower] then
      return lower
    end
  end
  return nil
end

local function escape_latex_opt(str)
  return (str
    :gsub("\\", "\\textbackslash{}")
    :gsub("{", "\\{")
    :gsub("}", "\\}")
    :gsub("%[", "{[}")
    :gsub("%]", "{]}"))
end

local function escape_typst_content(str)
  return (str
    :gsub("\\", "\\\\")
    :gsub("#", "\\#")
    :gsub("%$", "\\$")
    :gsub("@", "\\@")
    :gsub("<", "\\<")
    :gsub(">", "\\>")
    :gsub("%*", "\\*")
    :gsub("_", "\\_")
    :gsub("`", "\\`")
    :gsub("%[", "\\[")
    :gsub("%]", "\\]"))
end

function Meta(meta)
  if meta.is_vi == true then
    is_vietnamese = true
  elseif meta.lang then
    local lang_str = pandoc.utils.stringify(meta.lang):lower()
    if lang_str:match("^vi") then
      is_vietnamese = true
    end
  end
  return meta
end

function CodeBlock(el)
  for _, cls in ipairs(el.classes) do
    if cls:lower() == "mermaid" then
      if FORMAT:match("typst") then
        return pandoc.RawBlock("typst", "// [Omitted forbidden inline Mermaid block]")
      end
      return {}
    end
  end
  return el
end

function Cite(el)
  local has_cross_ref = false
  for _, cit in ipairs(el.citations) do
    if is_cross_ref_id(cit.id) then
      has_cross_ref = true
      break
    end
  end

  if FORMAT:match("latex") then
    if not has_cross_ref then
      return el
    end
    local out = {}
    local pending_bib = {}
    local function flush_bib()
      if #pending_bib > 0 then
        if #out > 0 then
          table.insert(out, pandoc.Space())
        end
        table.insert(out, pandoc.Cite({}, pending_bib))
        pending_bib = {}
      end
    end
    for _, cit in ipairs(el.citations) do
      if is_cross_ref_id(cit.id) then
        flush_bib()
        if #out > 0 then
          table.insert(out, pandoc.Str(", "))
        end
        table.insert(out, pandoc.RawInline("latex", "\\ref{" .. cit.id .. "}"))
      else
        -- Keep non-cross-ref citations as normal parenthetical BibLaTeX citations.
        local cloned = cit:clone()
        if cloned.mode == "AuthorInText" then
          cloned.mode = "NormalCitation"
        end
        table.insert(pending_bib, cloned)
      end
    end
    flush_bib()
    return out
  end

  if FORMAT:match("typst") then
    local parts = {}
    for _, cit in ipairs(el.citations) do
      if is_cross_ref_id(cit.id) then
        table.insert(parts, "@" .. cit.id)
      else
        local suffix = pandoc.utils.stringify(cit.suffix):gsub("^[,;%s]+", ""):gsub("%s+$", "")
        if suffix ~= "" then
          table.insert(
            parts,
            "#cite(<" .. cit.id .. ">, supplement: [" .. escape_typst_content(suffix) .. "])"
          )
        else
          table.insert(parts, "#cite(<" .. cit.id .. ">)")
        end
      end
    end
    return pandoc.RawInline("typst", table.concat(parts, " "))
  end

  if FORMAT:match("docx") and has_cross_ref then
    local out = {}
    local pending_bib = {}
    local function flush_bib()
      if #pending_bib > 0 then
        if #out > 0 then
          table.insert(out, pandoc.Space())
        end
        table.insert(out, pandoc.Cite({}, pending_bib))
        pending_bib = {}
      end
    end
    for _, cit in ipairs(el.citations) do
      if is_cross_ref_id(cit.id) then
        flush_bib()
        if #out > 0 then
          table.insert(out, pandoc.Str(", "))
        end
        table.insert(out, pandoc.Link({ pandoc.Str(cit.id) }, "#" .. cit.id))
      else
        local cloned = cit:clone()
        if cloned.mode == "AuthorInText" then
          cloned.mode = "NormalCitation"
        end
        table.insert(pending_bib, cloned)
      end
    end
    flush_bib()
    return out
  end

  return el
end

function Div(el)
  local env = find_theorem_class(el.classes)
  if not env then
    return el
  end

  local title = el.attributes["title"] or el.attributes["name"] or ""
  local id = el.identifier or ""
  local label_map = THEOREM_ENVS[env]
  local display_label = is_vietnamese and label_map.vi or label_map.en

  if FORMAT:match("latex") then
    local open_cmd = "\\begin{" .. env .. "}"
    if title ~= "" then
      open_cmd = open_cmd .. "[" .. escape_latex_opt(title) .. "]"
    end
    if id ~= "" then
      open_cmd = open_cmd .. "\\label{" .. id .. "}"
    end

    local result = { pandoc.RawBlock("latex", open_cmd) }
    for _, blk in ipairs(el.content) do
      table.insert(result, blk)
    end
    table.insert(result, pandoc.RawBlock("latex", "\\end{" .. env .. "}"))
    return result
  end

  if FORMAT:match("typst") then
    local heading_prefix = "*" .. display_label
    if title ~= "" then
      heading_prefix = heading_prefix .. " (" .. escape_typst_content(title) .. ")"
    end
    heading_prefix = heading_prefix .. ".* "

    if env == "proof" then
      local open_typ =
        '#block(width: 100%, inset: (left: 10pt, right: 6pt, top: 6pt, bottom: 6pt), stroke: (left: 1.5pt + rgb("#94a3b8")))[\n'
        .. heading_prefix
      local close_typ = "\n#h(1fr) $square$\n]"
      if id ~= "" then
        close_typ = close_typ .. " <" .. id .. ">"
      end
      local result = { pandoc.RawBlock("typst", open_typ) }
      for _, blk in ipairs(el.content) do
        table.insert(result, blk)
      end
      table.insert(result, pandoc.RawBlock("typst", close_typ))
      return result
    end

    local open_typ =
      '#figure(kind: "' .. env .. '", supplement: [' .. display_label .. '], '
      .. 'block(width: 100%, inset: 9pt, stroke: (left: 2.5pt + rgb("#0f766e")), fill: rgb("#f8fafc"), align(left)[\n'
      .. heading_prefix
    local close_typ = "\n]))"
    if id ~= "" then
      close_typ = close_typ .. " <" .. id .. ">"
    end
    local result = { pandoc.RawBlock("typst", open_typ) }
    for _, blk in ipairs(el.content) do
      table.insert(result, blk)
    end
    table.insert(result, pandoc.RawBlock("typst", close_typ))
    return result
  end

  if FORMAT:match("docx") then
    local prefix_text = display_label
    if title ~= "" then
      prefix_text = prefix_text .. " (" .. title .. ")"
    end
    prefix_text = prefix_text .. "."
    local lead_in = { pandoc.Strong({ pandoc.Str(prefix_text) }), pandoc.Space() }

    if #el.content > 0 and (el.content[1].t == "Para" or el.content[1].t == "Plain") then
      local new_inlines = {}
      for _, inl in ipairs(lead_in) do
        table.insert(new_inlines, inl)
      end
      for _, inl in ipairs(el.content[1].content) do
        table.insert(new_inlines, inl)
      end
      el.content[1].content = new_inlines
    else
      table.insert(el.content, 1, pandoc.Para(lead_in))
    end
    return el
  end

  return el
end

return {
  { Meta = Meta },
  { CodeBlock = CodeBlock, Cite = Cite, Div = Div },
}
