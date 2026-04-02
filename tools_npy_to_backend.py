#!/usr/bin/env python3
"""
tools_npy_to_backend.py

Hỗ trợ 2 cách dùng:
1) Kiểu cũ theo data-dir:
   - X_train.npy / X_train_adv.npy / X_test.npy / y_*.npy
2) Kiểu mới theo file trực tiếp:
   - --x-file / --y-file (ví dụ X_test_full_78.npy, y_test_full_78.npy)

Ý tưởng:
- Script gửi "flow dict" lên backend /api/ingest_bulk
- Nếu X có 50 cột: dùng selected_features.json (hoặc feature_names 50) là đủ
- Nếu X có 78 cột: cần một file feature list đúng 78 tên để map cột -> tên feature
- Backend/model có thể chỉ dùng 50 feature cho ML; script vẫn có thể gửi full raw feature dict.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests


ABS_MAX_VALUE = 1e12


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _sanitize_numeric(v: Any, abs_max: float = ABS_MAX_VALUE) -> float:
    try:
        x = float(v)
    except Exception:
        return 0.0
    if not math.isfinite(x):
        return 0.0
    if abs(x) > abs_max:
        return float(abs_max)
    return float(x)


def _ensure_2d(X: np.ndarray, name: str) -> np.ndarray:
    if X.ndim != 2:
        raise ValueError(f"{name} phải là mảng 2D, nhận được shape={X.shape}")
    return X


def _ensure_1d(y: np.ndarray, name: str) -> np.ndarray:
    if y.ndim == 2 and 1 in y.shape:
        return y.reshape(-1)
    if y.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1D, nhận được shape={y.shape}")
    return y


def _load_optional(path: Path) -> Optional[np.ndarray]:
    if path.exists():
        return np.load(path, allow_pickle=False)
    return None


def _parse_feature_file(path: Path) -> Optional[List[str]]:
    if not path.exists():
        return None

    obj = _load_json(path)

    # selected_features.json / full_features.json kiểu list trực tiếp
    if isinstance(obj, list) and obj:
        return [str(x) for x in obj]

    # config.json kiểu dict
    if isinstance(obj, dict):
        for key in ("raw_feature_names_78", "feature_names", "selected_feature_names_50_source"):
            names = obj.get(key)
            if isinstance(names, list) and names:
                return [str(x) for x in names]

    return None

def _load_feature_names(
    x_dim: int,
    data_dir: Optional[Path],
    deploy_dir: Optional[Path],
    raw_features_file: Optional[Path],
    selected_features_file: Optional[Path],
) -> List[str]:
    """
    Chiến lược:
    - Nếu người dùng đưa --raw-features-file: ưu tiên dùng file này
    - Nếu không, thử auto-detect
    - Nếu x_dim=50, ưu tiên selected_features.json
    - Nếu x_dim!=50, ưu tiên config/raw feature list trước
    """
    candidates: List[Tuple[str, Path]] = []

    if raw_features_file is not None:
        candidates.append(("raw_features_file", raw_features_file))

    if selected_features_file is not None:
        candidates.append(("selected_features_file", selected_features_file))

    if deploy_dir is not None:
        # Nếu là 50 chiều, ưu tiên selected trước
        if x_dim == 50:
            candidates.extend([
                ("deploy_selected", deploy_dir / "selected_features.json"),
                ("deploy_config", deploy_dir / "config.json"),
            ])
        else:
            candidates.extend([
                ("deploy_config", deploy_dir / "config.json"),
                ("deploy_selected", deploy_dir / "selected_features.json"),
            ])

    if data_dir is not None:
        if x_dim == 50:
            candidates.extend([
                ("data_selected", data_dir / "selected_features.json"),
                ("data_config", data_dir / "config.json"),
                ("parent_selected", data_dir.parent / "selected_features.json"),
                ("parent_config", data_dir.parent / "config.json"),
                ("grandparent_selected", data_dir.parent.parent / "selected_features.json"),
                ("grandparent_config", data_dir.parent.parent / "config.json"),
            ])
        else:
            candidates.extend([
                ("data_config", data_dir / "config.json"),
                ("data_selected", data_dir / "selected_features.json"),
                ("parent_config", data_dir.parent / "config.json"),
                ("parent_selected", data_dir.parent / "selected_features.json"),
                ("grandparent_config", data_dir.parent.parent / "config.json"),
                ("grandparent_selected", data_dir.parent.parent / "selected_features.json"),
            ])

    # fallback project-local
    if x_dim == 50:
        candidates.extend([
            ("project_selected", Path("datasets/v2/selected_features.json")),
            ("project_config", Path("datasets/v2/config.json")),
            ("deploy_exp9_config", Path("models/deploy_exp9/config.json")),
        ])
    else:
        candidates.extend([
            ("project_config", Path("datasets/v2/config.json")),
            ("project_selected", Path("datasets/v2/selected_features.json")),
            ("deploy_exp9_config", Path("models/deploy_exp9/config.json")),
        ])

    seen = set()
    for tag, p in candidates:
        p = p.expanduser().resolve()
        if str(p) in seen:
            continue
        seen.add(str(p))
        names = _parse_feature_file(p)
        if names:
            print(f"[FEATURES] candidate {tag}: {p} -> {len(names)} names")
            if len(names) == x_dim:
                print(f"[FEATURES] using {p}")
                return names

    raise ValueError(
        f"Không tìm được danh sách feature khớp số cột dữ liệu. "
        f"X hiện có {x_dim} cột. Hãy cung cấp file chứa đúng {x_dim} feature names "
        f"qua --raw-features-file hoặc sửa config/selected_features tương ứng."
    )


def _load_legacy_arrays(data_dir: Path, use_train: bool, use_test: bool, include_adv: bool) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    sources: List[str] = []

    if use_train:
        x_train = _load_optional(data_dir / "X_train.npy")
        y_train = _load_optional(data_dir / "y_train.npy")
        if x_train is None:
            raise FileNotFoundError(f"Thiếu file: {data_dir / 'X_train.npy'}")
        x_train = _ensure_2d(x_train, "X_train")
        xs.append(x_train)
        sources.extend(["train_benign"] * len(x_train))
        if y_train is not None:
            ys.append(_ensure_1d(y_train, "y_train"))

        if include_adv:
            x_adv = _load_optional(data_dir / "X_train_adv.npy")
            y_adv = _load_optional(data_dir / "y_train_adv.npy")
            if x_adv is None:
                raise FileNotFoundError(f"Thiếu file: {data_dir / 'X_train_adv.npy'}")
            x_adv = _ensure_2d(x_adv, "X_train_adv")
            xs.append(x_adv)
            sources.extend(["train_adv"] * len(x_adv))
            if y_adv is not None:
                ys.append(_ensure_1d(y_adv, "y_train_adv"))

    if use_test:
        x_test = _load_optional(data_dir / "X_test.npy")
        y_test = _load_optional(data_dir / "y_test.npy")
        if x_test is None:
            raise FileNotFoundError(f"Thiếu file: {data_dir / 'X_test.npy'}")
        x_test = _ensure_2d(x_test, "X_test")
        xs.append(x_test)
        sources.extend(["test"] * len(x_test))
        if y_test is not None:
            ys.append(_ensure_1d(y_test, "y_test"))

    if not xs:
        raise ValueError("Bạn phải chọn ít nhất một nguồn dữ liệu kiểu cũ: --use-train hoặc --use-test")

    X = np.vstack(xs).astype(np.float64)
    y: Optional[np.ndarray] = None

    if ys:
        total_y = np.concatenate(ys)
        if len(total_y) != len(X):
            raise ValueError(f"Tổng số nhãn ({len(total_y)}) không khớp số mẫu ({len(X)})")
        y = total_y

    return X, y, sources


def _load_direct_arrays(x_file: Path, y_file: Optional[Path], source_split: str) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    X = np.load(x_file, allow_pickle=False)
    X = _ensure_2d(X, x_file.name).astype(np.float64)
    y = None
    if y_file is not None:
        y = np.load(y_file, allow_pickle=False)
        y = _ensure_1d(y, y_file.name)
        if len(y) != len(X):
            raise ValueError(f"Số nhãn trong {y_file} ({len(y)}) không khớp số mẫu {x_file} ({len(X)})")
    sources = [source_split] * len(X)
    return X, y, sources


def _label_from_value(v: Any, source_split: Optional[str] = None) -> Tuple[Any, Optional[str]]:
    if v is None:
        return None, None

    if isinstance(v, (np.integer, np.floating)):
        v = v.item()

    if isinstance(v, (int, float)):
        iv = int(v)
        # Ưu tiên dùng source_split nếu có
        if source_split == "train_benign":
            return iv, None
        if source_split == "train_adv":
            return iv, "adv_or_attack"
        return iv, None if iv == 0 else "adv_or_attack"

    s = str(v).strip()
    if not s:
        return None, None
    if s.lower() in {"0", "benign", "normal"}:
        return s, None
    return s, s


def _row_to_flow(row: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
    if row.shape[0] != len(feature_names):
        raise ValueError(
            f"Số chiều của row ({row.shape[0]}) không khớp số feature_names ({len(feature_names)})"
        )

    flow: Dict[str, Any] = {}
    for feat, val in zip(feature_names, row):
        flow[str(feat)] = _sanitize_numeric(val)
    return flow


def _preview_payload(items: List[Dict[str, Any]], limit_keys: int = 15) -> None:
    if not items:
        print("[DEBUG] không có payload để preview")
        return

    print("[DEBUG] preview item đầu tiên:")
    sample = items[0]
    flow = sample.get("flow", {})
    print("  keys item:", list(sample.keys()))
    print("  flow keys (first):", list(flow.keys())[:limit_keys])
    for k in list(flow.keys())[:limit_keys]:
        print(f"    {k}: {flow[k]}")
    if "gt_label" in sample:
        print("  gt_label:", sample["gt_label"])
    if "gt_attack" in sample:
        print("  gt_attack:", sample["gt_attack"])
    if "source_split" in sample:
        print("  source_split:", sample["source_split"])


def main() -> None:
    ap = argparse.ArgumentParser()

    # Kiểu cũ theo thư mục
    ap.add_argument("--data-dir", default=None, help="Thư mục chứa X_*.npy và y_*.npy")

    # Kiểu mới theo file trực tiếp
    ap.add_argument("--x-file", default=None, help="Đường dẫn trực tiếp tới file X .npy")
    ap.add_argument("--y-file", default=None, help="Đường dẫn trực tiếp tới file y .npy")
    ap.add_argument("--source-split", default="test", help="Tag source_split khi dùng --x-file, ví dụ test_full_78")

    # Feature mapping
    ap.add_argument("--deploy-dir", default=None, help="Thư mục deploy/config, ví dụ datasets/v2 hoặc models/deploy_exp9")
    ap.add_argument("--raw-features-file", default=None, help="File chứa đúng danh sách feature names khớp số cột X")
    ap.add_argument("--selected-features-file", default=None, help="File selected_features.json (thường 50). Dùng để auto-detect khi X có 50 cột")

    # Backend
    ap.add_argument("--backend", default="http://127.0.0.1:5000", help="Backend base URL")
    ap.add_argument("--endpoint", default="/api/ingest_bulk", help="Ingest bulk endpoint")
    ap.add_argument("--batch", type=int, default=256, help="Số mẫu mỗi chunk")
    ap.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout")

    # Chọn tập kiểu cũ
    ap.add_argument("--use-train", action="store_true", help="Dùng X_train/y_train")
    ap.add_argument("--use-test", action="store_true", help="Dùng X_test/y_test")
    ap.add_argument("--include-adv", action="store_true", help="Kèm X_train_adv/y_train_adv khi dùng --use-train")

    # Tuỳ chọn chung
    ap.add_argument("--max-rows", type=int, default=None, help="Giới hạn số mẫu gửi")
    ap.add_argument("--shuffle", action="store_true", help="Trộn dữ liệu trước khi gửi")
    ap.add_argument("--seed", type=int, default=42, help="Seed cho shuffle")
    ap.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra dữ liệu, không gửi")

    args = ap.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve() if args.data_dir else None
    deploy_dir = Path(args.deploy_dir).expanduser().resolve() if args.deploy_dir else None
    raw_features_file = Path(args.raw_features_file).expanduser().resolve() if args.raw_features_file else None
    selected_features_file = Path(args.selected_features_file).expanduser().resolve() if args.selected_features_file else None
    x_file = Path(args.x_file).expanduser().resolve() if args.x_file else None
    y_file = Path(args.y_file).expanduser().resolve() if args.y_file else None

    url = args.backend.rstrip("/") + args.endpoint

    if x_file is not None:
        if not x_file.exists():
            raise FileNotFoundError(f"Không thấy x-file: {x_file}")
        X, y, sources = _load_direct_arrays(x_file, y_file, args.source_split)
    else:
        if data_dir is None or not data_dir.exists():
            raise FileNotFoundError("Bạn cần --data-dir hợp lệ nếu không dùng --x-file")
        X, y, sources = _load_legacy_arrays(
            data_dir=data_dir,
            use_train=args.use_train,
            use_test=args.use_test,
            include_adv=args.include_adv,
        )

    feature_names = _load_feature_names(
        x_dim=X.shape[1],
        data_dir=data_dir,
        deploy_dir=deploy_dir,
        raw_features_file=raw_features_file,
        selected_features_file=selected_features_file,
    )

    print(f"[FEATURES] loaded {len(feature_names)} feature names")
    print(f"[DATA] X shape = {X.shape}")
    print(f"[DATA] y present = {y is not None}")
    print(f"[DATA] source splits = {set(sources)}")

    if args.shuffle:
        rng = np.random.default_rng(args.seed)
        idx = np.arange(len(X))
        rng.shuffle(idx)
        X = X[idx]
        sources = [sources[i] for i in idx]
        if y is not None:
            y = y[idx]
        print(f"[DATA] shuffled with seed={args.seed}")

    if args.max_rows is not None:
        X = X[:args.max_rows]
        sources = sources[:args.max_rows]
        if y is not None:
            y = y[:args.max_rows]
        print(f"[DATA] truncated to {len(X)} rows")

    items: List[Dict[str, Any]] = []
    for i in range(len(X)):
        flow = _row_to_flow(X[i], feature_names)
        item: Dict[str, Any] = {
            "flow": flow,
            "ts": time.time() + i * 0.001,
            "source_split": sources[i],
        }
        if x_file is not None:
            item["data_source"] = "npy_direct"
        else:
            item["data_source"] = "npy_dataset"

        if y is not None:
            gt_label, gt_attack = _label_from_value(y[i], sources[i] if i < len(sources) else None)
            if gt_label is not None:
                item["gt_label"] = gt_label
            if gt_attack is not None:
                item["gt_attack"] = gt_attack
        items.append(item)

    _preview_payload(items)

    if args.dry_run:
        print("[DRY-RUN] Không gửi dữ liệu lên backend.")
        print(f"[DRY-RUN] URL đích: {url}")
        print(f"[DRY-RUN] Tổng số item: {len(items)}")
        return

    sent = 0
    for start in range(0, len(items), args.batch):
        end = min(start + args.batch, len(items))
        chunk = items[start:end]
        payload = {"items": chunk, "ts0": time.time()}

        r = requests.post(url, json=payload, timeout=args.timeout)
        print(f"[POST] chunk {start}:{end} status={r.status_code}")
        print(f"[POST] resp: {r.text[:500]}")
        r.raise_for_status()

        sent += len(chunk)
        print(f"[OK] sent {sent}/{len(items)}")

    print("[DONE] upload hoàn tất.")


if __name__ == "__main__":
    main()
