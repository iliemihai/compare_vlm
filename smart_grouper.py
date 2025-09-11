
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict, Any, Optional
import json
import math
import numpy as np
import cv2


@dataclass
class Element:
    id: str
    x0: float
    y0: float
    x1: float
    y1: float
    kind: str = "unknown"     # "text" | "image" | "shape" | "vector" | "unknown"
    parent: str | None = None
    zIndex: int | None = None
    text: str | None = None
    floating: bool | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def w(self) -> float: return max(0.0, self.x1 - self.x0)
    @property
    def h(self) -> float: return max(0.0, self.y1 - self.y0)
    @property
    def area(self) -> float: return self.w * self.h
    @property
    def cx(self) -> float: return (self.x0 + self.x1) / 2.0
    @property
    def cy(self) -> float: return (self.y0 + self.y1) / 2.0

@dataclass
class Container:
    id: str
    bbox: tuple[int,int,int,int]
    members: list[str]
    features: dict[str, Any] = field(default_factory=dict)
    label_hint: str | None = None
    conf_hint: float | None = None

def _minmax_from_frame(frame: dict[str, Any], placement: dict[str, Any] | None) -> tuple[float,float,float,float]:

    pts = []
    for key in ("topLeft","topRight","bottomRight","bottomLeft"):
        p = frame.get(key)
        if isinstance(p, (list,tuple)) and len(p)==2:
            pts.append((float(p[0]), float(p[1])))

    if not pts:
        return (0,0,0,0)

    tx = float(placement.get("tx", 0)) if placement else 0.0
    ty = float(placement.get("ty", 0)) if placement else 0.0
    xs = [p[0]+tx for p in pts]
    ys = [p[1]+ty for p in pts]

    return (min(xs), min(ys), max(xs), max(ys))

def _bbox_from_bounds(bounds: dict[str, Any], placement: dict[str, Any] | None) -> tuple[float,float,float,float]:

    w = float(bounds.get("width", 0.0))
    h = float(bounds.get("height", 0.0))
    tx = float(placement.get("tx", 0)) if placement else 0.0
    ty = float(placement.get("ty", 0)) if placement else 0.0

    return (tx, ty, tx + w, ty + h)

def _infer_kind(node: dict[str, Any]) -> str:
    t = (node.get("type") or "").lower()
    shape_type = (node.get("shapeType") or "").lower()
    if t in ("text","textbox","richtext"): return "text"
    if t in ("image","bitmap","picture","photo"): return "image"
    if t in ("shape","rectangle","line","ellipse","polygon","path") or shape_type:
        return "shape"
    if t in ("vector","svg"): return "vector"
    if t in ("user_group","group"): return "group"
    return "unknown"

def parse_gdr_json(data: Any) -> tuple[list[Element], dict[str, dict[str,Any]]]:
    """
    Parse a GDR-like JSON structure (list or dict) into a list of Elements.
    Returns (elements, nodes_by_id). nodes_by_id keeps original raw nodes for future reference.
    """
    nodes: list[dict[str, Any]] = []
    nodes_by_id: dict[str, dict[str,Any]] = {}

    if isinstance(data, list):
        nodes = data
    elif isinstance(data, dict):
        for key in ("elements","items","objects","nodes"):
            if key in data and isinstance(data[key], list):
                nodes = data[key]
                break
        if not nodes and "slides" in data:
            for slide in data["slides"]:
                nodes.extend(slide.get("elements", []))
    else:
        raise ValueError("Unsupported JSON structure for GDR data")

    elements: List[Element] = []
    for node in nodes:
        nid = str(node.get("id"))
        if not nid:
            continue
        nodes_by_id[nid] = node
        placement = node.get("placement") or node.get("transform")
        frame = node.get("frame")
        bounds = node.get("bounds")
        if frame:
            x0,y0,x1,y1 = _minmax_from_frame(frame, placement)
        elif bounds:
            x0,y0,x1,y1 = _bbox_from_bounds(bounds, placement)
        else:
            x0 = float(node.get("x0", node.get("x", 0.0)))
            y0 = float(node.get("y0", node.get("y", 0.0)))
            x1 = float(node.get("x1", x0 + float(node.get("w", 0.0))))
            y1 = float(node.get("y1", y0 + float(node.get("h", 0.0))))

        kind = _infer_kind(node)
        parent = node.get("parent")
        zIndex = node.get("zIndex") or node.get("z") or node.get("order")
        text = node.get("text") or node.get("string") or None
        floating = node.get("floating")

        el = Element(id=nid, x0=x0, y0=y0, x1=x1, y1=y1,
                     kind=kind, parent=parent, zIndex=zIndex, text=text,
                     floating=floating, raw=node)
        elements.append(el)

    return elements, nodes_by_id

def iou(a: tuple[int,int,int,int], b: tuple[int,int,int,int]) -> float:
    ax0,ay0,ax1,ay1 = a; bx0,by0,bx1,by1 = b
    ix0,iy0 = max(ax0,bx0), max(ay0,by0)
    ix1,iy1 = min(ax1,bx1), min(ay1,by1)
    iw, ih = max(0, ix1-ix0), max(0, iy1-iy0)
    inter = iw*ih

    if inter == 0: 
        return 0.0

    Aa = (ax1-ax0)*(ay1-ay0); Ab = (bx1-bx0)*(by1-by0)

    return inter / (Aa + Ab - inter + 1e-6)

def edge_gap(a: tuple[int,int,int,int], b: tuple[int,int,int,int]) -> int:
    ax0,ay0,ax1,ay1 = a; bx0,by0,bx1,by1 = b
    dx = max(0, max(ax0, bx0) - min(ax1, bx1))
    dy = max(0, max(ay0, by0) - min(ay1, by1))

    return max(dx, dy)

class UnionFind:

    def __init__(self, n:int):
        self.p = list(range(n))
        self.sz = [1]*n

    def find(self, x:int)->int:
        while self.p[x]!=x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a:int, b:int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: 
            return
        if self.sz[ra] < self.sz[rb]: 
            ra, rb = rb, ra
        self.p[rb] = ra; self.sz[ra] += self.sz[rb]

def _entropy_gray(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim==3 else img
    hist = cv2.calcHist([g],[0],None,[256],[0,256]).ravel() + 1e-6
    p = hist / hist.sum()

    return float(-(p * np.log2(p)).sum())

def _grid_score(img_crop: np.ndarray) -> float:
    if img_crop.size == 0: 
        return 0.0
    
    g = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY) if img_crop.ndim==3 else img_crop
    e = cv2.Canny(g, 100, 200)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3,g.shape[1]//40), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3,g.shape[0]//40)))
    h = cv2.morphologyEx(e, cv2.MORPH_OPEN, hk)
    v = cv2.morphologyEx(e, cv2.MORPH_OPEN, vk)
    hs = h.sum()/(255.0*h.size); vs = v.sum()/(255.0*v.size)

    return float(min(hs,vs)*2 + hs + vs)

def _wordmark_score(members: list[Element]) -> float:
    ms = sorted(members, key=lambda m: m.x0)
    if len(ms) < 3 or len(ms) > 20: 
        return 0.0
    ys = [ (m.y0+m.y1)/2 for m in ms ]
    heights = [ (m.y1-m.y0) for m in ms ]
    width_ratio = np.median([(m.x1-m.x0)/max(1,(m.y1-m.y0)) for m in ms])
    baseline_var = np.std(ys)/max(1, np.median(heights))
    gaps = [max(0, ms[i+1].x0 - ms[i].x1) for i in range(len(ms)-1)]
    gap_cv = np.std(gaps)/max(1e-6, np.mean(gaps)) if np.mean(gaps)>0 else 999
    score = 0.0
    if width_ratio < 0.8: 
        score += 0.5
    if baseline_var < 0.3: 
        score += 0.4
    if gap_cv < 1.0: 
        score += 0.2

    return float(min(1.0, score))

def crop(img: np.ndarray, bbox: tuple[int,int,int,int]) -> np.ndarray:
    H, W = img.shape[:2]
    x0,y0,x1,y1 = bbox
    x0 = max(0, min(W, x0)); x1 = max(0, min(W, x1))
    y0 = max(0, min(H, y0)); y1 = max(0, min(H, y1))
    if x1 <= x0 or y1 <= y0: 
        return img[0:0,0:0]
    return img[y0:y1, x0:x1].copy()

def build_containers(elements: list[Element], slide_img: np.ndarray) -> list[Container]:
    """
    Build containers:
     - Start from explicit 'user_group' nodes (treat them as pre-defined containers by parent)
     - For everything else, cluster by proximity/overlap/alignment into visual containers
     - For overlays (text on shape/image), items will end up in the same cluster
    """
    H, W = slide_img.shape[:2]

    group_nodes = {e.id for e in elements if e.kind == "group" or (e.raw.get("type","").lower()=="user_group")}
    members_by_group: Dict[str, List[Element]] = {gid: [] for gid in group_nodes}
    for e in elements:
        if e.parent in group_nodes:
            members_by_group[e.parent].append(e)

    containers: list[Container] = []
    used = set()

    for gid, members in members_by_group.items():
        if not members:
            continue
        x0 = min(int(m.x0) for m in members)
        y0 = min(int(m.y0) for m in members)
        x1 = max(int(m.x1) for m in members)
        y1 = max(int(m.y1) for m in members)
        containers.append(Container(
            id=f"container_{gid}",
            bbox=(x0,y0,x1,y1),
            members=[m.id for m in members]
        ))
        used.update(m.id for m in members)

    remaining = [e for e in elements if e.id not in used and e.kind != "group"]
    n = len(remaining)
    if n > 0:
        uf = UnionFind(n)
        NEAR_X = int(0.02 * W) + 6
        NEAR_Y = int(0.02 * H) + 6
        ALIGN_Y = 0.30
        ALIGN_X = 0.30
        for i in range(n):
            ai = remaining[i]
            ab = (int(ai.x0),int(ai.y0),int(ai.x1),int(ai.y1))
            for j in range(i+1, n):
                bj = remaining[j]
                bb = (int(bj.x0),int(bj.y0),int(bj.x1),int(bj.y1))
                if iou(ab, bb) > 0.15:
                    uf.union(i,j); 
                    continue

                gap = edge_gap(ab, bb)
                same_line = abs(ai.cy - bj.cy) <= ALIGN_Y * max(ai.h, bj.h)
                same_col  = abs(ai.cx - bj.cx) <= ALIGN_X * max(ai.w, bj.w)
                if (same_line and gap <= NEAR_X) or (same_col and gap <= NEAR_Y):
                    uf.union(i,j); 
                    continue

        idx_to_root = [uf.find(i) for i in range(n)]
        groups: Dict[int, List[Element]] = {}
        for k,root in enumerate(idx_to_root):
            groups.setdefault(root, []).append(remaining[k])
        for root, members in groups.items():
            x0 = min(int(m.x0) for m in members)
            y0 = min(int(m.y0) for m in members)
            x1 = max(int(m.x1) for m in members)
            y1 = max(int(m.y1) for m in members)
            containers.append(Container(
                id=f"container_auto_{root}",
                bbox=(x0,y0,x1,y1),
                members=[m.id for m in members]
            ))

    for C in containers:
        crop_img = crop(slide_img, C.bbox)
        grid = _grid_score(crop_img)
        ent  = _entropy_gray(crop_img)

        text_count = 0
        text_area = 0.0
        for mid in C.members:
            el = next((e for e in elements if e.id == mid), None)
            if el and el.kind == "text":
                text_count += 1
                text_area += el.area
        x0,y0,x1,y1 = C.bbox
        Ar = (x1-x0)*(y1-y0) / max(1.0, slide_img.shape[0]*slide_img.shape[1])
        C.features = {
            "area_ratio": Ar,
            "entropy": float(ent),
            "grid_score": float(grid),
            "text_count": int(text_count),
            "overlap_text_pct": float(text_area / max(1.0, (x1-x0)*(y1-y0))),
        }
    return containers

def draw_labeled_bbox(img: np.ndarray, bbox: tuple[int,int,int,int], label: str) -> np.ndarray:
    out = img.copy()
    x0,y0,x1,y1 = bbox
    cv2.rectangle(out, (x0,y0), (x1,y1), (0,0,255), 2)
    cv2.putText(out, label, (x0+4, y0+18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2, cv2.LINE_AA)
    return out

def make_sprite_sheet(slide_img: np.ndarray, containers: list[Container], thumb_h: int = 256, cols:int = 4) -> np.ndarray:
    thumbs = []
    for C in containers:
        c = crop(slide_img, C.bbox)
        if c.size == 0:
            c = np.zeros((thumb_h, thumb_h, 3), dtype=np.uint8)
        c = draw_labeled_bbox(c, (2,2, c.shape[1]-2, c.shape[0]-2), C.id)
        h, w = c.shape[:2]
        new_w = max(1, int(w * (thumb_h / float(h))))
        c = cv2.resize(c, (new_w, thumb_h), interpolation=cv2.INTER_AREA)
        thumbs.append(c)
    if not thumbs:
        return np.zeros((thumb_h, thumb_h, 3), dtype=np.uint8)
    rows = math.ceil(len(thumbs) / cols)
    row_imgs = []
    i = 0
    for r in range(rows):
        row = thumbs[i:i+cols]
        i += cols
        max_w = max(im.shape[1] for im in row)
        padded = []
        for im in row:
            if im.shape[1] < max_w:
                pad = max_w - im.shape[1]
                im = cv2.copyMakeBorder(im, 0,0,0,pad, cv2.BORDER_CONSTANT, value=(0,0,0))
            padded.append(im)
        row_img = cv2.hconcat(padded)
        row_imgs.append(row_img)
    sheet = cv2.vconcat(row_imgs)
    return sheet

def make_member_overlay(container: Container, slide_img: np.ndarray, elements: list[Element]) -> np.ndarray:
    """
    Create an image for Pass B: container crop with member boxes overlayed + tiny labels.
    """
    cimg = crop(slide_img, container.bbox)
    x0,y0,_,_ = container.bbox
    out = cimg.copy()
    for mid in container.members:
        el = next((e for e in elements if e.id == mid), None)
        if not el: continue
        ex0,ey0,ex1,ey1 = int(el.x0-x0), int(el.y0-y0), int(el.x1-x0), int(el.y1-y0)
        color = (0,255,0) if (el.kind in ("image","shape")) else (255,0,0)
        cv2.rectangle(out, (ex0,ey0), (ex1,ey1), color, 2)
        tag = f"{mid}"
        cv2.putText(out, tag, (ex0+2, max(12,ey0+14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    return out

KEEP_POLICY_DEFAULT = {
    "keep": ["logo","decoration","background","title","subtitle","author","date"],
    "remove": ["content","image","table","chart"],
    "aggressiveness": "conservative"
}

def pack_passA_payload(slide_img: np.ndarray, containers: list[Container], page_id: str,
                       policy: dict[str,Any] | None = None) -> dict[str, Any]:
    """
    Prepare metadata for Pass A. The caller sends the full slide image and a sprite sheet image separately.
    """
    H,W = slide_img.shape[:2]
    meta = {
        "page_id": page_id,
        "policy": policy or KEEP_POLICY_DEFAULT,
        "containers": []
    }
    for C in containers:
        x0,y0,x1,y1 = C.bbox
        meta["containers"].append({
            "id": C.id,
            "bbox_norm": [x0/float(W), y0/float(H), x1/float(W), y1/float(H)],
            "features": C.features
        })
    return meta

def pack_passB_payload(container: Container, overlay_img_id: str, elements: list[Element],
                       slide_img: np.ndarray) -> dict[str, Any]:
    """
    Prepare metadata for Pass B for a specific SPLIT container.
    overlay_img_id is the path or identifier of the overlay image we generate for this container.
    """
    H,W = slide_img.shape[:2]
    x0,y0,x1,y1 = container.bbox
    members = []
    for mid in container.members:
        el = next((e for e in elements if e.id == mid), None)
        if not el: continue
        members.append({
            "id": el.id,
            "bbox_norm": [(el.x0)/W, (el.y0)/H, (el.x1)/W, (el.y1)/H],
            "kind": el.kind,
            "text_preview": (el.text[:60] if el.text else None)
        })
    return {
        "container_id": container.id,
        "overlay_image_ref": overlay_img_id,
        "members": members
    }

def apply_passA(containers: list[Container], passA_json: list[dict[str,Any]]) -> dict[str,str]:
    """
    Map container_id -> decision (KEEP/REMOVE/SPLIT)
    """
    decisions = {}
    by_id = {C.id:C for C in containers}
    for item in passA_json:
        cid = item.get("id")
        dec = (item.get("decision") or "").upper()
        if cid in by_id and dec in ("KEEP","REMOVE","SPLIT"):
            decisions[cid] = dec

    for C in containers:
        if C.id not in decisions:
            decisions[C.id] = "KEEP"
    return decisions

def apply_passB(container: Container, passB_json: dict[str, Any]) -> tuple[set, set]:
    """
    For a single container, return (keep_member_ids, remove_member_ids) from passB_json.
    """
    keep = set(passB_json.get("keep", []))
    remove = set(passB_json.get("remove", []))

    legit = set(container.members)
    keep = keep & legit
    remove = remove & legit

    undecided = legit - keep - remove
    keep |= undecided
    return keep, remove

def propagate_decisions(elements: list[Element],
                        containers: list[Container],
                        passA_decisions: dict[str,str],
                        passB_map: dict[str, tuple[set,set]] | None = None) -> dict[str, str]:
    """
    Final per-element decision: element_id -> KEEP/REMOVE.
    - For containers marked KEEP/REMOVE, all members inherit.
    - For SPLIT, use passB_map[cid] keep/remove sets.
    In case an element belongs to multiple containers (rare), KEEP wins.
    """
    decision: dict[str, str] = {}
    for C in containers:
        dec = passA_decisions.get(C.id, "KEEP")
        if dec == "KEEP":
            for mid in C.members:
                decision[mid] = "KEEP"
        elif dec == "REMOVE":
            for mid in C.members:
                if decision.get(mid) != "KEEP":
                    decision[mid] = "REMOVE"
        elif dec == "SPLIT" and passB_map and C.id in passB_map:
            keep_set, remove_set = passB_map[C.id]
            for mid in keep_set:
                decision[mid] = "KEEP"
            for mid in remove_set:
                if decision.get(mid) != "KEEP":
                    decision[mid] = "REMOVE"
        else:
            for mid in C.members:
                if decision.get(mid) not in ("KEEP","REMOVE"):
                    decision[mid] = "KEEP"
    return decision

def nonmax_containers(containers: list[Container], iou_thresh: float = 0.7) -> list[Container]:
    if not containers: 
        return []

    containers = sorted(containers, key=lambda C: (C.bbox[2]-C.bbox[0])*(C.bbox[3]-C.bbox[1]), reverse=True)
    out: list[Container] = []
    for C in containers:
        if all(iou(C.bbox, K.bbox) <= iou_thresh for K in out):
            out.append(C)
    return out

def _norm_bbox(bbox: tuple[int,int,int,int], slide_shape: tuple[int,int]) -> tuple[float,float,float,float]:
    H, W = slide_shape[:2]
    x0,y0,x1,y1 = bbox
    return (x0/float(W), y0/float(H), x1/float(W), y1/float(H))

def _iou_norm(a: tuple[float,float,float,float], b: tuple[float,float,float,float]) -> float:
    ax0,ay0,ax1,ay1 = a; bx0,by0,bx1,by1 = b
    ix0,iy0 = max(ax0,bx0), max(ay0,by0)
    ix1,iy1 = min(ax1,bx1), min(ay1,by1)
    iw, ih = max(0.0, ix1-ix0), max(0.0, iy1-iy0)
    inter = iw*ih
    if inter <= 0: 
        return 0.0
    Aa = (ax1-ax0)*(ay1-ay0); Ab = (bx1-bx0)*(by1-by0)

    return inter / (Aa + Ab - inter + 1e-6)

def discover_template_clusters(containers_per_page: list[list[Container]],
                               slide_shape: tuple[int,int],
                               iou_thresh: float = 0.6,
                               min_freq: float = 0.4) -> list[dict[str,Any]]:
    """
    Cluster container bboxes across the whole deck (normalized coords).
    Returns clusters with mean bbox and frequency (fraction of pages where present).
    """
    norm_boxes = []
    for page_idx, clist in enumerate(containers_per_page):
        seen = set()
        for C in clist:
            nb = _norm_bbox(C.bbox, slide_shape)
            norm_boxes.append({"page": page_idx, "bbox": nb, "id": C.id})
    if not norm_boxes: return []

    clusters: list[list[dict[str,Any]]] = []
    for item in norm_boxes:
        placed = False
        for cl in clusters:
            cb = cl[0]["bbox"]
            if _iou_norm(item["bbox"], cb) >= iou_thresh:
                cl.append(item); placed = True; break
        if not placed:
            clusters.append([item])

    out = []
    num_pages = max([it["page"] for it in norm_boxes]) + 1 if norm_boxes else 1
    for cl in clusters:
        xs0, ys0, xs1, ys1 = [], [], [], []
        pages = set()
        for it in cl:
            x0,y0,x1,y1 = it["bbox"]
            xs0.append(x0); ys0.append(y0); xs1.append(x1); ys1.append(y1)
            pages.add(it["page"])
        freq = len(pages) / float(num_pages)
        if freq >= min_freq:
            out.append({
                "bbox": (float(np.median(xs0)), float(np.median(ys0)),
                         float(np.median(xs1)), float(np.median(ys1))),
                "freq": freq
            })
    return out

def is_template_member(C: Container, clusters: list[dict[str,Any]]) -> bool:
    for cl in clusters:
        if _iou_norm(_norm_bbox(C.bbox, (1,1)), cl["bbox"]) >= 0.6:
            return True
    return False


def build_cleanup_report(elements: list[Element],
                         containers: list[Container],
                         passA_decisions: dict[str,str],
                         passA_roles: dict[str,str] | None,
                         element_keep_remove: dict[str,str]) -> dict[str,Any]:
    """
    Produce a compact report the caller can persist:
      - remove_ids: list of primitive element IDs to delete
      - keep_ids: list of primitive element IDs to keep
      - container_roles: map container_id -> role_hint (if provided)
    """
    remove_ids = [eid for eid,dec in element_keep_remove.items() if dec == "REMOVE"]
    keep_ids = [eid for eid,dec in element_keep_remove.items() if dec == "KEEP"]
    roles = {}
    if passA_roles:
        roles = {cid: passA_roles[cid] for cid in passA_roles.keys() if cid in {C.id for C in containers}}
    return {
        "remove_ids": remove_ids,
        "keep_ids": keep_ids,
        "container_roles": roles,
        "stats": {
            "num_elements": len(elements),
            "num_containers": len(containers),
            "num_remove": len(remove_ids),
            "num_keep": len(keep_ids)
        }
    }
