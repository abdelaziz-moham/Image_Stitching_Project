"""Simple standalone Streamlit GUI inside notebooks/.

Run from inside notebooks/:
    streamlit run app.py
"""

import os
import heapq
from itertools import combinations

import cv2
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st

# مسارات نسبية جوه نفس الفولدر بس
DATA_ROOT = "data"
OUTPUT_DIR = "output"
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# Pipeline functions (same simple logic as panorama_stitching.ipynb)
# --------------------------------------------------------------------------
def load_from_folder(folder, max_width=1280):
    color_imgs, gray_imgs = {}, {}
    for name in sorted(f for f in os.listdir(folder) if f.lower().endswith(EXTS)):
        buf = np.fromfile(os.path.join(folder, name), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            continue
        if img.shape[1] > max_width:
            img = cv2.resize(img, (max_width, int(img.shape[0] * max_width / img.shape[1])))
        color_imgs[name] = img
        gray_imgs[name] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return color_imgs, gray_imgs


def load_from_uploads(files, max_width=1280):
    color_imgs, gray_imgs = {}, {}
    for f in files:
        buf = np.frombuffer(f.getvalue(), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            continue
        if img.shape[1] > max_width:
            img = cv2.resize(img, (max_width, int(img.shape[0] * max_width / img.shape[1])))
        color_imgs[f.name] = img
        gray_imgs[f.name] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return color_imgs, gray_imgs


def corners(img):
    h, w = img.shape[:2]
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)


def weight_map(mask):
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, 0)
    d = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    return (d / max(d.max(), 1e-8)).astype(np.float32)


def feather_blend(warped, masks):
    h, w, c = next(iter(warped.values())).shape
    num = np.zeros((h, w, c), np.float32)
    den = np.zeros((h, w), np.float32)
    for n in warped:
        wt = weight_map(masks[n])
        num += warped[n].astype(np.float32) * wt[:, :, None]
        den += wt
    out = np.zeros_like(num)
    ok = den > 1e-8
    out[ok] = num[ok] / den[ok][:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def multiband_blend(warped, masks, levels=5):
    names = list(warped)
    h, w, _ = warped[names[0]].shape
    levels = max(1, min(levels, int(np.floor(np.log2(max(1, min(h, w))))) - 2))
    union = np.logical_or.reduce([masks[n] for n in names])
    wts = np.stack([weight_map(masks[n]) for n in names])
    best, covered = wts.argmax(0), wts.max(0) > 0
    sb, sw = None, None
    for i, n in enumerate(names):
        img_f = warped[n].astype(np.float32)
        if not masks[n].all() and masks[n].any():
            _, lbl = cv2.distanceTransformWithLabels((~masks[n]).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(masks[n])
            ly = np.zeros(int(lbl.max()) + 1, np.int32)
            lx = np.zeros_like(ly)
            ly[lbl[ys, xs]], lx[lbl[ys, xs]] = ys, xs
            holes = ~masks[n]
            img_f[holes] = img_f[ly[lbl[holes]], lx[lbl[holes]]]
        gp = [img_f]
        for _ in range(levels - 1):
            gp.append(cv2.pyrDown(gp[-1]))
        lp = [gp[k] - cv2.pyrUp(gp[k + 1], dstsize=(gp[k].shape[1], gp[k].shape[0])) for k in range(levels - 1)] + [gp[-1]]
        wp = [cv2.GaussianBlur(((best == i) & covered).astype(np.float32), (0, 0), 1.0)]
        for _ in range(levels - 1):
            wp.append(cv2.pyrDown(wp[-1]))
        if sb is None:
            sb = [np.zeros_like(b) for b in lp]
            sw = [np.zeros(b.shape[:2], np.float32) for b in lp]
        for k in range(levels):
            sb[k] += lp[k] * wp[k][:, :, None]
            sw[k] += wp[k]
    bl = [np.divide(b, tw[:, :, None], out=np.zeros_like(b), where=tw[:, :, None] > 1e-8) for b, tw in zip(sb, sw)]
    res = bl[-1]
    for k in range(levels - 2, -1, -1):
        res = cv2.pyrUp(res, dstsize=(bl[k].shape[1], bl[k].shape[0])) + bl[k]
    res = np.clip(np.rint(res), 0, 255).astype(np.uint8)
    res[~union] = 0
    return res


def crop_by_mask(img, masks):
    x, y, w, h = cv2.boundingRect(np.logical_or.reduce(list(masks.values())).astype(np.uint8))
    return img[y:y + h, x:x + w]


def run_stitching(color_imgs, gray_imgs, ratio=0.75, ransac_thr=4.0, blend="multiband", levels=5):
    cv2.setRNGSeed(42)

    # Phase 02 - SIFT
    sift = cv2.SIFT_create()
    features = {}
    for name, gray in gray_imgs.items():
        kps, desc = sift.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            features[name] = ([], None)
            continue
        order = sorted(range(len(kps)), key=lambda i: kps[i].response, reverse=True)[:5000]
        features[name] = ([kps[i] for i in order], desc[order])

    # Phase 03 - Matching
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches_all = {}
    for a, b in combinations(sorted(features), 2):
        kpa, da = features[a]
        kpb, db = features[b]
        if da is None or db is None or len(da) < 2 or len(db) < 2:
            matches_all[(a, b)] = []
            continue
        knn = flann.knnMatch(da.astype(np.float32), db.astype(np.float32), k=2)
        good = sorted(
            [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance],
            key=lambda m: m.distance,
        )
        used_a, used_b, unique = set(), set(), []
        for m in good:
            pa, pb = kpa[m.queryIdx].pt, kpb[m.trainIdx].pt
            if pa not in used_a and pb not in used_b:
                used_a.add(pa)
                used_b.add(pb)
                unique.append(m)
        matches_all[(a, b)] = unique

    # Phase 04 - Homography
    pairs = []
    for (a, b), ms in matches_all.items():
        if len(ms) < 8:
            pairs.append({"a": a, "b": b, "good": len(ms), "inliers": 0, "ratio": 0.0, "score": 0.0, "H": None, "mask": None, "accepted": False})
            continue
        pa = np.float32([features[a][0][m.queryIdx].pt for m in ms]).reshape(-1, 1, 2)
        pb = np.float32([features[b][0][m.trainIdx].pt for m in ms]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, ransac_thr)
        if H is None or mask is None:
            pairs.append({"a": a, "b": b, "good": len(ms), "inliers": 0, "ratio": 0.0, "score": 0.0, "H": None, "mask": None, "accepted": False})
            continue
        mask = mask.ravel().astype(bool)
        inliers = int(mask.sum())
        inl_ratio = inliers / len(ms)
        det = abs(np.linalg.det((H / H[2, 2])[:2, :2])) if abs(H[2, 2]) > 1e-12 else 0
        ok = inliers >= 8 and inl_ratio >= 0.25 and 0.05 < det < 20
        pairs.append({
            "a": a, "b": b, "good": len(ms), "inliers": inliers,
            "ratio": round(inl_ratio, 3), "score": inliers * inl_ratio,
            "H": H if ok else None, "mask": mask, "accepted": ok,
        })

    # Phase 05 - Graph & Order
    G = nx.Graph()
    G.add_nodes_from(sorted(features))
    for p in pairs:
        if p["accepted"]:
            G.add_edge(p["a"], p["b"], weight=p["score"], inliers=p["inliers"], H=p["H"])

    if G.number_of_edges() == 0:
        return {"error": "No valid overlapping image pairs found."}

    comp = max(nx.connected_components(G), key=len)
    mst = nx.maximum_spanning_tree(G.subgraph(comp), weight="weight")
    start = min(comp, key=lambda n: (mst.degree[n], n))
    dists = nx.single_source_dijkstra_path_length(mst, start, weight="weight")
    far = max(dists, key=dists.get)
    order = list(nx.dfs_preorder_nodes(mst, source=far))
    ref_name = nx.center(mst)[0]

    # Phase 06 - Global Alignment
    to_ref, pq = {ref_name: np.eye(3)}, []
    for nb in G.neighbors(ref_name):
        heapq.heappush(pq, (-G[ref_name][nb]["weight"], ref_name, nb))
    while pq:
        _, parent, child = heapq.heappop(pq)
        if child in to_ref:
            continue
        e = G[child][parent]
        is_direct = any(p["accepted"] and p["a"] == child and p["b"] == parent for p in pairs)
        H_cp = e["H"] if is_direct else np.linalg.inv(e["H"])
        H = to_ref[parent] @ H_cp
        to_ref[child] = H / H[2, 2]
        for nb in G.neighbors(child):
            if nb not in to_ref:
                heapq.heappush(pq, (-G[child][nb]["weight"], child, nb))

    pts = np.vstack([cv2.perspectiveTransform(corners(color_imgs[n]), H) for n, H in to_ref.items()]).reshape(-1, 2)
    xmin, ymin = np.floor(pts.min(0)).astype(int)
    xmax, ymax = np.ceil(pts.max(0)).astype(int)
    canvas_size = (int(xmax - xmin), int(ymax - ymin))
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], np.float64)

    warped, masks = {}, {}
    for n, H in to_ref.items():
        warped[n] = cv2.warpPerspective(color_imgs[n], T @ H, canvas_size)
        masks[n] = cv2.warpPerspective(np.full(color_imgs[n].shape[:2], 255, np.uint8), T @ H, canvas_size) > 0

    # Phase 07 - Blending & Crop
    blended = feather_blend(warped, masks) if blend == "feather" else multiband_blend(warped, masks, levels=levels)
    pano = crop_by_mask(blended, masks)
    cv2.imencode(".png", pano)[1].tofile(os.path.join(OUTPUT_DIR, f"panorama_{blend}.png"))

    return {
        "color_imgs": color_imgs,
        "features": features,
        "matches_all": matches_all,
        "pairs": pairs,
        "G": G,
        "order": order,
        "ref_name": ref_name,
        "warped": warped,
        "masks": masks,
        "panorama": pano,
        "blend": blend,
    }


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def draw_inliers_outliers(img_a, kps_a, img_b, kps_b, matches, mask=None, max_draw=150):
    """Draw matched lines side by side: green = inlier, red = outlier."""
    h = max(img_a.shape[0], img_b.shape[0])
    canvas = np.zeros((h, img_a.shape[1] + img_b.shape[1], 3), dtype=np.uint8)
    canvas[:img_a.shape[0], :img_a.shape[1]] = img_a
    canvas[:img_b.shape[0], img_a.shape[1]:] = img_b
    offset = img_a.shape[1]

    if not matches:
        return canvas

    ids = np.arange(len(matches))
    if len(ids) > max_draw:
        ids = np.linspace(0, len(matches) - 1, max_draw).astype(int)

    for i in ids:
        m = matches[i]
        p1 = (int(kps_a[m.queryIdx].pt[0]), int(kps_a[m.queryIdx].pt[1]))
        p2 = (int(kps_b[m.trainIdx].pt[0]) + offset, int(kps_b[m.trainIdx].pt[1]))
        is_inlier = mask is not None and i < len(mask) and bool(mask[i])
        color = (0, 200, 0) if is_inlier else (0, 0, 220)  # BGR: green / red
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, color, -1)
        cv2.circle(canvas, p2, 3, color, -1)
    return canvas


# --------------------------------------------------------------------------
# Streamlit UI
# --------------------------------------------------------------------------
st.set_page_config(page_title="Panorama Stitching", page_icon="🖼️", layout="wide")
st.title("🖼️ Panorama Stitching")
st.caption("Standalone app matching `panorama_stitching.ipynb` (Phases 01 – 07)")

if "res" not in st.session_state:
    st.session_state["res"] = None

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Images Source", ["Local Folder (data/)", "Upload Images"], horizontal=True)

    selected_folder = None
    uploaded = None
    if mode == "Local Folder (data/)":
        subfolders = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))]) if os.path.isdir(DATA_ROOT) else []
        if subfolders:
            pick = st.selectbox("Choose folder", subfolders, index=0)
            selected_folder = os.path.join(DATA_ROOT, pick)
        else:
            st.warning("No subfolders found in `data/`.")
    else:
        uploaded = st.file_uploader("Upload 2+ images", type=[e.lstrip(".") for e in EXTS], accept_multiple_files=True)

    max_width = st.slider("Max width (px)", 480, 1920, 1280, step=80)
    ratio = st.slider("Ratio threshold", 0.5, 0.9, 0.75, step=0.05)
    ransac_thr = st.slider("RANSAC threshold (px)", 1.0, 10.0, 4.0, step=0.5)
    blend = st.radio("Blending", ["multiband", "feather"], horizontal=True)
    levels = st.slider("Pyramid levels", 1, 7, 5, disabled=(blend != "multiband"))

    run_btn = st.button("Run Stitching", type="primary", width="stretch")

if run_btn:
    if mode == "Local Folder (data/)":
        if not selected_folder:
            st.error("Please choose a folder inside `data/`.")
            st.stop()
        c_imgs, g_imgs = load_from_folder(selected_folder, max_width=max_width)
    else:
        if not uploaded or len(uploaded) < 2:
            st.error("Please upload at least 2 images.")
            st.stop()
        c_imgs, g_imgs = load_from_uploads(uploaded, max_width=max_width)

    if len(c_imgs) < 2:
        st.error("Need at least 2 valid images.")
    else:
        with st.spinner("Running Phases 01 – 07..."):
            st.session_state["res"] = run_stitching(c_imgs, g_imgs, ratio=ratio, ransac_thr=ransac_thr, blend=blend, levels=levels)

res = st.session_state["res"]
if res is None:
    st.info("Select a folder from `data/` or upload images, then click **Run Stitching**.")
    st.stop()

if "error" in res:
    st.error(res["error"])
    st.stop()

pano = res["panorama"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Images", len(res["color_imgs"]))
c2.metric("Accepted Pairs", sum(1 for p in res["pairs"] if p["accepted"]))
c3.metric("Reference", res["ref_name"])
c4.metric("Panorama Size", f"{pano.shape[1]}×{pano.shape[0]}")

t_pano, t_imgs, t_match, t_graph = st.tabs(["Final Panorama", "Input & Keypoints", "Matches & Homography", "Graph & Order"])

with t_pano:
    st.image(to_rgb(pano), caption=f"Panorama ({res['blend']} blending)", width="stretch")
    ok, png = cv2.imencode(".png", pano)
    if ok:
        st.download_button("Download PNG", png.tobytes(), file_name=f"panorama_{res['blend']}.png", mime="image/png")

with t_imgs:
    pick_img = st.selectbox("Select image", list(res["color_imgs"].keys()))
    kps = res["features"][pick_img][0]
    col1, col2 = st.columns(2)
    col1.image(to_rgb(res["color_imgs"][pick_img]), caption="Original (resized)", width="stretch")
    drawn = cv2.drawKeypoints(res["color_imgs"][pick_img].copy(), kps, None, color=(0, 255, 0))
    col2.image(to_rgb(drawn), caption=f"SIFT ({len(kps)} keypoints)", width="stretch")

with t_match:
    df = pd.DataFrame([{k: p[k] for k in ("a", "b", "good", "inliers", "ratio", "accepted")} for p in res["pairs"]])
    st.dataframe(df, width="stretch", hide_index=True)

    sorted_pairs = sorted(res["pairs"], key=lambda p: p["score"], reverse=True)
    pair_labels = [
        f"{p['a']}  ↔  {p['b']}  ({p['inliers']} inliers | {'Accepted' if p['accepted'] else 'Rejected'})"
        for p in sorted_pairs
    ]
    sel_col, draw_col = st.columns([2, 1])
    chosen_idx = sel_col.selectbox("Choose image pair", range(len(sorted_pairs)), format_func=lambda i: pair_labels[i])
    max_draw = draw_col.slider("Max lines", 30, 300, 150, step=10)

    chosen = sorted_pairs[chosen_idx]
    a, b = chosen["a"], chosen["b"]
    outliers = chosen["good"] - chosen["inliers"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Good Matches", chosen["good"])
    m2.metric("🟢 Inliers", chosen["inliers"])
    m3.metric("🔴 Outliers", outliers)

    vis = draw_inliers_outliers(
        res["color_imgs"][a], res["features"][a][0],
        res["color_imgs"][b], res["features"][b][0],
        res["matches_all"][(a, b)],
        mask=chosen["mask"],
        max_draw=max_draw,
    )
    st.image(to_rgb(vis), caption=f"{a} ↔ {b} | Green = Inliers ({chosen['inliers']}) | Red = Outliers ({outliers})", width="stretch")

with t_graph:
    st.write("**Best Order:** " + " → ".join(res["order"]))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    G = res["G"]
    pos = nx.spring_layout(G, seed=42)
    nx.draw(
        G, pos, ax=ax, with_labels=True, node_size=2400, font_color="white",
        node_color=["#f59e0b" if n == res["ref_name"] else "#2563eb" for n in G.nodes()],
    )
    nx.draw_networkx_edge_labels(G, pos, {(u, v): f"{d['inliers']}" for u, v, d in G.edges(data=True)}, ax=ax)
    ax.axis("off")
    st.pyplot(fig)
