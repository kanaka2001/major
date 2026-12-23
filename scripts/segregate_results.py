"""
VTU Major Project: Intelligent Medicinal Plant Recognition
Utility Script: scripts/segregate_results.py

Purpose:
Segregate tested image data based on prediction confidence/accuracy (> 80% or user threshold).
- Automatically creates the 'results/' folder.
- Evaluates input images using the trained Hybrid CNN–ViT model.
- Filters images meeting the accuracy/confidence threshold (default: >= 0.80 / 80%).
- Copies qualifying images into 'results/' (organized by species or flat).
- Produces a detailed audit log (manifest.csv and summary.json) with original paths,
  copied paths, predicted species, confidence scores, and accuracy validation.

Usage:
  # 1. Segregate images tested via web app / pipeline runs (reports/pipeline_runs):
  .venv/bin/python3 scripts/segregate_results.py --source uploads --threshold 0.80

  # 2. Segregate test partition samples (dataset/splits_manifest.csv):
  .venv/bin/python3 scripts/segregate_results.py --source test_split --limit 100 --threshold 0.80

  # 3. Segregate images from any custom test folder:
  .venv/bin/python3 scripts/segregate_results.py --source assets/sample_images --threshold 0.80
"""

import os
import sys
import glob
import shutil
import argparse
import json
import csv
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

WORKSPACE_ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from src.inference.uncertainty import UncertaintyRouter
from src.data.dataset import safe_load_rgb_image


def find_input_images(source: str, workspace_root: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Discovers image files according to the selected source mode.
    Returns list of dicts: {"path": str, "ground_truth": Optional[str]}
    """
    items = []

    if source.lower() in ("uploads", "pipeline_runs", "reports"):
        runs_dir = os.path.join(workspace_root, "reports", "pipeline_runs")
        patterns = ["upload_*.jpg", "upload_*.jpeg", "upload_*.png", "temp_*.jpg"]
        matched_files = set()
        for pat in patterns:
            for p in glob.glob(os.path.join(runs_dir, pat)):
                matched_files.add(p)
        
        for p in sorted(matched_files):
            items.append({
                "path": p,
                "ground_truth": None,
                "source_tag": "uploaded_tested_image"
            })

    elif source.lower() in ("test_split", "splits_manifest"):
        manifest_path = os.path.join(workspace_root, "dataset", "splits_manifest.csv")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Splits manifest not found at: {manifest_path}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Handle possible carriage return in header or split column
                split_val = row.get("split", "").strip()
                if split_val == "test":
                    rel_path = row.get("rel_path", "").strip()
                    abs_path = os.path.join(workspace_root, rel_path)
                    species = row.get("species", "").strip()
                    if os.path.exists(abs_path):
                        items.append({
                            "path": abs_path,
                            "ground_truth": species,
                            "source_tag": "test_split"
                        })
                        if limit and len(items) >= limit:
                            break

    else:
        # Custom directory or file path
        target_path = os.path.abspath(source)
        if not os.path.exists(target_path):
            # Check relative to workspace
            target_path = os.path.join(workspace_root, source)

        if not os.path.exists(target_path):
            raise FileNotFoundError(f"Source path not found: {source}")

        if os.path.isfile(target_path):
            items.append({"path": target_path, "ground_truth": None, "source_tag": "custom_file"})
        elif os.path.isdir(target_path):
            exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
            found = []
            for ext in exts:
                found.extend(glob.glob(os.path.join(target_path, "**", ext), recursive=True))
            for p in sorted(set(found)):
                items.append({"path": p, "ground_truth": None, "source_tag": "custom_dir"})

    if limit and len(items) > limit:
        items = items[:limit]

    return items


def segregate_tested_images(
    source: str = "uploads",
    threshold: float = 0.80,
    output_dir: str = "results",
    by_species: bool = True,
    limit: Optional[int] = None,
    require_correct_if_known: bool = True
) -> Dict[str, Any]:
    """
    Main segregation routine.
    """
    out_path = os.path.abspath(output_dir) if os.path.isabs(output_dir) else os.path.join(WORKSPACE_ROOT, output_dir)
    os.makedirs(out_path, exist_ok=True)

    print(f"\n{'='*75}")
    print(f"IMAGE DATA SEGREGATION PIPELINE (Threshold: >= {threshold * 100:.1f}%)")
    print(f"{'='*75}")
    print(f"Source mode         : {source}")
    print(f"Output directory    : {out_path}")
    print(f"Organize by species : {by_species}")
    print(f"Accuracy threshold  : {threshold * 100:.1f}%")

    # 1. Initialize router and model
    print("\n[1/3] Loading Hybrid CNN-ViT Model and Class Metadata...")
    router = UncertaintyRouter()
    print("      Model loaded successfully on device:", router.device)

    # 2. Discover images
    print("\n[2/3] Collecting images for segregation...")
    image_items = find_input_images(source=source, workspace_root=WORKSPACE_ROOT, limit=limit)
    print(f"      Discovered {len(image_items)} candidate images to evaluate.")

    if not image_items:
        print("      ⚠️ No images found matching the source specification.")
        return {
            "total_evaluated": 0,
            "total_segregated": 0,
            "segregated_files": [],
            "output_dir": out_path
        }

    # 3. Process images
    print(f"\n[3/3] Evaluating images and copying qualifying files (Confidence >= {threshold * 100:.1f}%)...")
    manifest_rows = []
    segregated_records = []
    total_evaluated = 0
    total_qualified = 0

    for idx, item in enumerate(image_items, 1):
        img_path = item["path"]
        gt = item.get("ground_truth")
        total_evaluated += 1

        try:
            tensor, _ = router._prepare_tensor(img_path)
            pred = router.predict_local(tensor)
        except Exception as e:
            print(f"  [{idx}/{len(image_items)}] ❌ Error evaluating {os.path.basename(img_path)}: {e}")
            continue

        conf = pred["confidence"]
        species = pred["species"]
        organ = pred["organ"]
        top1_pct = conf * 100.0

        is_accurate = None
        if gt:
            # Check species match (ignoring case and underscores)
            clean_gt = gt.replace(" ", "_").lower()
            clean_pred = species.replace(" ", "_").lower()
            is_accurate = (clean_gt == clean_pred)

        meets_confidence = (conf >= threshold)
        meets_accuracy = True
        if gt and require_correct_if_known:
            meets_accuracy = is_accurate

        qualifies = meets_confidence and meets_accuracy

        dest_file_path = None
        if qualifies:
            total_qualified += 1
            if by_species:
                species_dir = os.path.join(out_path, species)
                os.makedirs(species_dir, exist_ok=True)
                dest_file_name = f"{Path(img_path).stem}_conf_{int(top1_pct)}pct{Path(img_path).suffix}"
                dest_file_path = os.path.join(species_dir, dest_file_name)
            else:
                dest_file_name = f"{species}_{Path(img_path).stem}_conf_{int(top1_pct)}pct{Path(img_path).suffix}"
                dest_file_path = os.path.join(out_path, dest_file_name)

            shutil.copy2(img_path, dest_file_path)
            status_symbol = "✅ COPIED"
        else:
            status_symbol = "⏭️ SKIPPED"

        print(
            f"  [{idx}/{len(image_items)}] {status_symbol} {os.path.basename(img_path):<32} "
            f"-> Pred: {species} ({top1_pct:.2f}%)"
            + (f" | GT: {gt} (Match: {is_accurate})" if gt else "")
        )

        record = {
            "original_path": img_path,
            "filename": os.path.basename(img_path),
            "ground_truth": gt,
            "predicted_species": species,
            "predicted_organ": organ,
            "confidence": round(conf, 4),
            "confidence_percentage": f"{top1_pct:.2f}%",
            "is_correct_prediction": is_accurate,
            "meets_threshold": meets_confidence,
            "segregated": qualifies,
            "destination_path": dest_file_path
        }
        segregated_records.append(record)

    # 4. Save Manifest & Summary
    manifest_csv_path = os.path.join(out_path, "segregation_manifest.csv")
    with open(manifest_csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "filename", "original_path", "predicted_species", "confidence",
            "confidence_percentage", "ground_truth", "is_correct_prediction",
            "segregated", "destination_path"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in segregated_records:
            writer.writerow({k: r.get(k) for k in fieldnames})

    summary_json_path = os.path.join(out_path, "segregation_summary.json")
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "threshold_applied": threshold,
        "threshold_percentage": f"{threshold * 100:.1f}%",
        "total_evaluated": total_evaluated,
        "total_segregated": total_qualified,
        "segregation_rate": f"{(total_qualified / total_evaluated * 100):.2f}%" if total_evaluated > 0 else "0.0%",
        "output_directory": out_path,
        "manifest_csv": manifest_csv_path,
        "species_counts": {}
    }

    # Count by species among segregated
    for r in segregated_records:
        if r["segregated"]:
            sp = r["predicted_species"]
            summary["species_counts"][sp] = summary["species_counts"].get(sp, 0) + 1

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'-'*75}")
    print("SEGREGATION AUDIT SUMMARY:")
    print(f"  Total Images Evaluated : {total_evaluated}")
    print(f"  Images >= {threshold*100:.1f}% Segregated: {total_qualified}")
    print(f"  Manifest CSV Saved     : {manifest_csv_path}")
    print(f"  Summary JSON Saved     : {summary_json_path}")
    print(f"  Species Breakdown      : {summary['species_counts']}")
    print(f"{'='*75}\n")

    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Segregate tested images with > 80% accuracy/confidence into results/ folder."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="uploads",
        help="Source of images: 'uploads' (reports/pipeline_runs), 'test_split' (splits_manifest.csv), or directory path."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.80,
        help="Confidence/Accuracy threshold between 0.0 and 1.0 (default: 0.80 for 80%%)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Destination directory to copy high-accuracy images into (default: 'results')."
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Store all images in a flat directory rather than organizing by species subfolders."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of images to evaluate (optional, e.g. 50 or 100)."
    )
    parser.add_argument(
        "--allow-mismatches",
        action="store_true",
        help="If ground truth is known, copy even if predicted species differs from ground truth as long as confidence >= threshold."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    segregate_tested_images(
        source=args.source,
        threshold=args.threshold,
        output_dir=args.output_dir,
        by_species=not args.flat,
        limit=args.limit,
        require_correct_if_known=not args.allow_mismatches
    )
