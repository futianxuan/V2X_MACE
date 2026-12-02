"""Fail-fast checks for an uploaded V2X-MACE/SCOPE AutoDL workspace."""
import argparse
import importlib
import os
import platform
import shutil
import sys


def check_import(module, label=None):
    try:
        imported = importlib.import_module(module)
    except Exception as exc:
        raise RuntimeError("Cannot import {}: {}".format(label or module, exc))
    print("[OK] import {}".format(label or module))
    return imported


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-data", action="store_true",
        help="fail when root_dir or validate_dir is missing")
    return parser.parse_args()


def main():
    args = parse_args()
    print("Platform:", platform.platform())
    print("Python:", sys.version.split()[0])
    torch = check_import("torch")
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
    if torch.version.cuda is None:
        raise RuntimeError("PyTorch is CPU-only")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch cannot see the GPU. Check the AutoDL instance and CUDA image.")
    print("GPU:", torch.cuda.get_device_name(0))
    print("nvcc:", shutil.which("nvcc") or "not found (extension builds need it)")

    check_import("spconv.pytorch", "spconv.pytorch")
    check_import("cumm")
    check_import("MultiScaleDeformableAttention")
    overlaps = check_import("v2xvit.utils.box_overlaps")
    if not hasattr(overlaps, "bbox_overlaps"):
        raise RuntimeError("box_overlaps extension has no bbox_overlaps function")
    check_import("v2xvit.models.mace_modules")

    config = os.environ.get(
        "V2X_MACE_CONFIG", "v2xvit/hypes_yaml/mace_opv2v.yaml")
    if not os.path.isfile(config):
        raise RuntimeError("Configuration does not exist: {}".format(config))
    from v2xvit.hypes_yaml.yaml_utils import load_yaml
    hypes = load_yaml(config)
    missing = [key for key in ("root_dir", "validate_dir")
               if not os.path.isdir(hypes[key])]
    if missing:
        message = "Set these dataset paths in {}: {}".format(
            config, ", ".join(missing))
        if args.require_data:
            raise RuntimeError(message)
        print("[ACTION] " + message)
    else:
        print("[OK] dataset directories")
    print("AutoDL preflight passed")


if __name__ == "__main__":
    main()
