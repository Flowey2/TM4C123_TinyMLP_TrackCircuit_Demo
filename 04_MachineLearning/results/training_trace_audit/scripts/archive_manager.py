# -*- coding: utf-8 -*-
"""SHA256 清单、归档与完整性检查。"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import ensure_dir, format_bytes, now_iso, sha256_file, write_json  # noqa: E402


def _iter_files(exp_dir: Path):
    for p in sorted(exp_dir.rglob("*")):
        if p.is_file():
            yield p


def run(exp_dir: str | Path, *, logger=None, create_zip: bool = True) -> dict:
    exp_dir = Path(exp_dir)
    log = logger.info if logger else print
    archive_path = exp_dir.parent / f"{exp_dir.name}_archive.zip"
    archive_info_path = exp_dir.parent / f"{exp_dir.name}_archive_info.json"
    skip_names = {"sha256_manifest.json", "SHA256SUMS.txt", "integrity_check.json",
                  "archive_info.json"}
    archive_info = {
        "created_at": now_iso(),
        "experiment": exp_dir.name,
        "zip_requested": bool(create_zip),
        "zip_created": False,
    }

    if create_zip:
        total = sum(p.stat().st_size for p in _iter_files(exp_dir) if p.name not in skip_names)
        free = shutil.disk_usage(exp_dir).free
        if free < total + 1_000_000_000:
            archive_info["skip_reason"] = (
                f"剩余空间 {format_bytes(free)} 不足以再打包 {format_bytes(total)} 并保留 1GB 余量")
            log("跳过 ZIP：%s", archive_info["skip_reason"])
        else:
            tmp = archive_path.with_suffix(".zip.part")
            with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
                for p in _iter_files(exp_dir):
                    if p.name in skip_names:
                        continue
                    rel = p.relative_to(exp_dir).as_posix()
                    comp = zipfile.ZIP_STORED if p.suffix in (".h5", ".npz") else zipfile.ZIP_DEFLATED
                    zf.write(p, arcname=f"{exp_dir.name}/{rel}", compress_type=comp,
                             compresslevel=1 if comp == zipfile.ZIP_DEFLATED else None)
            tmp.replace(archive_path)
            archive_info.update({
                "zip_created": True,
                "zip_path": str(archive_path),
                "zip_size_bytes": int(archive_path.stat().st_size),
                "zip_size_human": format_bytes(archive_path.stat().st_size),
                "zip_sha256": sha256_file(archive_path),
            })
            log("归档完成: %s (%s)", archive_path, format_bytes(archive_path.stat().st_size))
    write_json(archive_info_path, archive_info)

    files = []
    total = 0
    for p in _iter_files(exp_dir):
        if p.name in skip_names:
            continue
        size = int(p.stat().st_size)
        total += size
        files.append({
            "path": p.relative_to(exp_dir).as_posix(),
            "size_bytes": size,
            "sha256": sha256_file(p),
        })
    manifest = {
        "created_at": now_iso(),
        "experiment": exp_dir.name,
        "algorithm": "SHA256",
        "n_files": len(files),
        "total_bytes": total,
        "total_human": format_bytes(total),
        "archive_info_path": str(archive_info_path),
        "archive": {k: v for k, v in archive_info.items()
                    if k in ("zip_path", "zip_sha256", "zip_size_bytes", "zip_created")},
        "files": files,
    }
    write_json(exp_dir / "sha256_manifest.json", manifest)
    lines = [f"{item['sha256']}  {item['path']}" for item in files]
    (exp_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("SHA256 清单: %d 个文件，%s", len(files), format_bytes(total))
    return manifest


def verify(exp_dir: str | Path, *, logger=None) -> dict:
    """重新计算并对比清单。"""
    exp_dir = Path(exp_dir)
    log = logger.info if logger else print
    with open(exp_dir / "sha256_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    bad = []
    for item in manifest["files"]:
        p = exp_dir / item["path"]
        if not p.exists():
            bad.append({"path": item["path"], "reason": "missing"})
        elif sha256_file(p) != item["sha256"]:
            bad.append({"path": item["path"], "reason": "sha256_mismatch"})
    result = {"checked": len(manifest["files"]), "bad": bad,
              "ok": len(bad) == 0, "checked_at": now_iso()}
    write_json(exp_dir.parent / f"{exp_dir.name}_integrity_check.json", result)
    log("完整性检查: %d 个文件，问题 %d 个", result["checked"], len(bad))
    return result


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else AUDIT_ROOT / "records" / "experiment_001"
    if len(sys.argv) > 2 and sys.argv[2] == "verify":
        print(json.dumps(verify(target), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(run(target), ensure_ascii=False, indent=2))