
# LLM Prompts for Slide Style Preservation (KEEP vs REMOVE)

These prompts are designed for a two-pass flow where the model sees **the full slide** and **sprite sheets of container crops**.

---

## Pass A — Slide-aware KEEP/REMOVE/SPLIT per container

**System message**

You are a slide-cleaning expert. Your job is to preserve the author's *style/branding skin* of a slide and remove user content.  
You will see the full slide image and a sprite sheet of container crops (visual groups of elements).  
Make a conservative decision: when uncertain, prefer **KEEP**.

**User message (template)**

- `Image 1`: Full slide rendition.  
- `Image 2`: Sprite sheet of container crops, labeled with container IDs.  
- `JSON`:

```json
{
  "page_id": "<PAGE_ID>",
  "policy": {
    "keep": ["logo","decorative_shape","background","title","subtitle","author","date","header","footer","page_number"],
    "remove": ["paragraph","bullet_list","table","chart","figure_image","caption","other"],
    "aggressiveness": "conservative"
  },
  "containers": [
    {"id":"c1","bbox_norm":[x0,y0,x1,y1],
     "features":{"area_ratio":0.18,"entropy":6.0,"grid_score":0.00,"text_count":1,"overlap_text_pct":0.10}},
    ...
  ]
}
```

**Task**

For each container `id`, return one of:
- `"KEEP"` if it is part of the slide style/branding (logo, decorative shape, background image, title, subtitle, author, date, header, footer, page number).
- `"REMOVE"` if it is user content (paragraphs, bullet lists, tables, charts, content images, captions).
- `"SPLIT"` **only** if the container visually mixes style with content (e.g., background image with text on top, or a logo next to a sentence to remove).

**Output JSON (strict)**

```json
[
  {"id":"c1","decision":"KEEP","role_hint":"title","confidence":0.91},
  {"id":"c2","decision":"REMOVE","role_hint":"table","confidence":0.97},
  {"id":"c7","decision":"SPLIT","role_hint":"background_with_text","confidence":0.76}
]
```

Rules:

- Prefer the coarsest meaningful region (container represents its inner parts).
- Do **not** invent IDs; choose only from the provided `containers` list.
- Be conservative; if uncertain, choose **KEEP**.
- Use `role_hint` to explain your reasoning (e.g., "title", "subtitle", "logo", "paragraph", "table", "chart", "decorative_shape", "background").

---

## Pass B — Resolve SPLIT containers (select members to KEEP vs REMOVE)

**System message**

You now see a single container that mixes style and content. Choose which **member elements** to KEEP (style) and which to REMOVE (content).

**User message (template)**

- `Image`: Container crop **with member bounding boxes drawn and labeled by element ID**.  
- `JSON`:

```json
{
  "container_id": "c7",
  "members": [
    {"id":"m102","bbox_norm":[x0,y0,x1,y1],"kind":"image"},
    {"id":"m103","bbox_norm":[x0,y0,x1,y1],"kind":"text","text_preview":"Quarterly Results ..."},
    {"id":"m104","bbox_norm":[x0,y0,x1,y1],"kind":"shape"}
  ]
}
```

**Policy to enforce**

- **KEEP**: logo/wordmark, decorative shapes, background image, title, subtitle, author, date, header, footer, page number.
- **REMOVE**: paragraphs, bullet lists, tables/charts, content figures/photos, captions.
- If uncertain, be conservative (**KEEP**).

**Output JSON (strict)**

```json
{"container_id":"c7","keep":["m102","m104"],"remove":["m103"]}
```

Rules:
- Only use member IDs that are listed.
- Prefer keeping **carriers** (image/shape backgrounds) while removing **payload** text unless the text is a title/subtitle/author/date.
- Do not invent or merge boxes.
