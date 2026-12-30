"""Reproducible Stage-1 near-duplicate grouping for SkinDiseaseBD.

Links any within-class image pair (i, j) when:
  - colour-histogram correlation >= 0.97, OR
  - >= 10 good SIFT matches AND colour-histogram correlation >= 0.95, OR
  - >= 30 good SIFT matches.

Connected components define initial source-lesion clusters for Stage-2 visual
contact-sheet verification (to merge missed zoomed variants and confirm zero
false merges).
"""

import argparse
import os
from collections import defaultdict
import cv2
import numpy as np
import pandas as pd

HARMONIZED_MAP = {
    "Dermatitis": "Contact Dermatitis",
    "Eczema": "Eczema",
    "Scabies": "Scabies",
    "Tinea Ringworm": "Tinea",
    "Vitiligo": "EXCLUDED_Vitiligo",
}


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def compute_color_hist(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 16, 16], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten().astype(np.float32)


def count_sift_matches(des1, des2, bf, ratio=0.75):
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return 0
    knn = bf.knnMatch(des1, des2, k=2)
    return sum(1 for pair in knn if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance)


def group_class_folder(folder_path, orig_cls):
    files = sorted(
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    n = len(files)
    sift = cv2.SIFT_create()
    bf = cv2.BFMatcher(cv2.NORM_L2)

    hists, descs = [], []
    for fn in files:
        img = cv2.imread(os.path.join(folder_path, fn))
        hists.append(compute_color_hist(img))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, des = sift.detectAndCompute(gray, None)
        descs.append(des)

    uf = UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            corr = float(cv2.compareHist(hists[i], hists[j], cv2.HISTCMP_CORREL))
            if corr >= 0.97:
                uf.union(i, j)
                continue
            n_matches = count_sift_matches(descs[i], descs[j], bf)
            if (n_matches >= 10 and corr >= 0.95) or (n_matches >= 30):
                uf.union(i, j)

    comps = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)

    # Sort clusters largest-first for deterministic IDs
    sorted_clusters = sorted(comps.values(), key=lambda idxs: (-len(idxs), files[idxs[0]]))
    rows = []
    for g_idx, idxs in enumerate(sorted_clusters):
        gid = f"{orig_cls.replace(' ', '_')}_{g_idx}"
        for i in idxs:
            rows.append({
                "original_class": orig_cls,
                "harmonized_class": HARMONIZED_MAP.get(orig_cls, f"EXCLUDED_{orig_cls}"),
                "filename": files[i],
                "group_id": gid,
                "group_size": len(idxs),
            })
    return rows, len(sorted_clusters)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bd-dir", required=True, help="Path to SkinDiseaseBD 'Updated Images' directory")
    parser.add_argument("--out-csv", default="skindiseasebd_groups_stage1.csv", help="Output CSV path")
    args = parser.parse_args()

    all_rows = []
    for cls_name in sorted(os.listdir(args.bd_dir)):
        cls_dir = os.path.join(args.bd_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        rows, n_groups = group_class_folder(cls_dir, cls_name)
        all_rows.extend(rows)
        print(f"{cls_name:18s}: {len(rows):4d} images -> {n_groups:3d} Stage-1 clusters")

    df = pd.DataFrame(all_rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved {len(df)} rows across {df['group_id'].nunique()} total clusters to {args.out_csv}")


if __name__ == "__main__":
    main()
