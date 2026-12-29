"""CLI。Windows PowerShellでも同じ引数を使用できる。"""
import argparse
import json
import logging
import sys
from pathlib import Path
from .config import load_config
from .logging_setup import setup_logging
from .pipeline import run_stage

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="BlueArchive-TL v0.2.0 動画UI認識基盤")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.json")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, desc in [("inspect", "動画情報"), ("index", "全フレームの時刻を取得"),
                       ("frames", "PNG保存（インデックスがなければ作成）"), ("all", "時刻取得＋PNG保存（従来互換）"), ("recognize", "全フレームUI認識（PNG不要）")]:
        p = sub.add_parser(name, help=desc)
        p.add_argument("video", type=Path)
        if name != "inspect":
            p.add_argument("--force", action="store_true", help="既存キャッシュも再生成")
        if name in ("frames", "all", "recognize"):
            p.add_argument("--start", type=int, default=0, help="開始フレーム番号（含む）")
            p.add_argument("--end", type=int, help="終了フレーム番号（含む）")
        if name == "recognize":
            p.add_argument("--profile", type=Path, help="UI認識プロファイルのJSON")
        if name == "all":
            p.add_argument("--index-only", action="store_true", help="PNGを保存しない")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        setup_logging(cfg.work_dir)
        result = run_stage(args.command, args.video, cfg, start=getattr(args, "start", 0),
                           end=getattr(args, "end", None), force=getattr(args, "force", False),
                           index_only=getattr(args, "index_only", False), profile=getattr(args,"profile",None))
        print(json.dumps(result, ensure_ascii=False, indent=2) if isinstance(result, dict) else str(result))
        return 0
    except Exception:
        logging.exception("処理に失敗しました")
        return 1
    except KeyboardInterrupt:
        logging.warning("中断しました")
        return 130
