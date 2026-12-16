"""Run the real-image pipeline. Usage (from project root): python run_real.py [path-to-src]"""
import sys, itertools
from pathlib import Path
sys.path.insert(0, "src")
import cv2, numpy as np
from image_loader import load_images
from preprocessing import preprocess_records
from feature_detector import extract_from_processed
from pair_analyzer import PairAnalyzer
from image_graph import build_image_graph, graph_summary
from image_ordering import order_images

records = load_images("data/test_images")
for r in records: print(r.name, r.ok, r.shape)
processed = preprocess_records(records)
features = extract_from_processed(processed)
for n,f in features.items():
    print(n, f.n_keypoints, f.descriptor_shape, f.descriptors.dtype, "processed", processed[n].shape)
for order in (["tajm3.jpg","tajm2.jpg","tajm4.jpg","tajm1.jpg"], sorted(features), ["tajm4.jpg","tajm1.jpg","tajm3.jpg","tajm2.jpg"]):
    cv2.setRNGSeed(42)
    shuffled = {n: features[n] for n in order}
    results = PairAnalyzer().analyze_all_pairs(shuffled)
    g = build_image_graph(results, image_names=order)
    print("\nINPUT:", order)
    for x in results:
        print(f"  {x.image_a[:-4]}-{x.image_b[:-4]} good={x.good_matches} inliers={x.inliers} ratio={x.inlier_ratio:.2f} score={x.match_score:.1f} accepted={x.accepted}")
    print("  summary:", graph_summary(g))
    print("  orders:", order_images(g).orders)
