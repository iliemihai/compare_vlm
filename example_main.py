
# example_main.py
# Example CLI showing how to use smart_grouper on a slide image and a GDR JSON file.
# This does not call an LLM; it prepares the payloads and writes images/JSON you can send to your model.

import json, os, sys
import cv2
from smart_grouper import (
    parse_gdr_json, build_containers, nonmax_containers,
    make_sprite_sheet, pack_passA_payload, make_member_overlay, pack_passB_payload
)

def main(slide_img_path: str, gdr_json_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    slide = cv2.imread(slide_img_path)
    if slide is None:
        raise RuntimeError(f"Cannot read slide image: {slide_img_path}")
    with open(gdr_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    elements, _nodes = parse_gdr_json(data)
    containers = build_containers(elements, slide)
    containers = nonmax_containers(containers, iou_thresh=0.7)

    # Sprite sheet for Pass A
    sheet = make_sprite_sheet(slide, containers, thumb_h=256, cols=4)
    sheet_path = os.path.join(out_dir, "passA_sprite_sheet.png")
    full_path  = os.path.join(out_dir, "slide_full.png")
    cv2.imwrite(sheet_path, sheet)
    cv2.imwrite(full_path, slide)

    # Pass A payload
    passA_meta = pack_passA_payload(slide, containers, page_id="page_001")
    with open(os.path.join(out_dir, "passA_payload.json"), "w", encoding="utf-8") as f:
        json.dump(passA_meta, f, ensure_ascii=False, indent=2)

    # For demonstration, also emit one overlay for potential Pass B usage (first container)
    if containers:
        overlay = make_member_overlay(containers[0], slide, elements)
        overlay_path = os.path.join(out_dir, f"passB_overlay_{containers[0].id}.png")
        cv2.imwrite(overlay_path, overlay)
        passB_meta = pack_passB_payload(containers[0], overlay_path, elements, slide)
        with open(os.path.join(out_dir, f"passB_payload_{containers[0].id}.json"), "w", encoding="utf-8") as f:
            json.dump(passB_meta, f, ensure_ascii=False, indent=2)

    print(f"Wrote outputs to {out_dir}")
    print(f" - Full slide: {full_path}")
    print(f" - Pass A sprite sheet: {sheet_path}")
    print(f" - Pass A metadata: {os.path.join(out_dir, 'passA_payload.json')}")
    if containers:
        print(f" - Pass B overlay: {overlay_path}")
        print(f" - Pass B metadata: {os.path.join(out_dir, f'passB_payload_{containers[0].id}.json')}")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python example_main.py <slide_img_path> <gdr_json_path> <out_dir>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
