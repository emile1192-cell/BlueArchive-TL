"""コマンドを暗記せずに使える対話式メニュー（ローカルPython完結）。"""
from pathlib import Path
from .review import lookup
from .config import load_config
import subprocess
import sys
from typing import Optional

from .export_tl import export_draft_txt
from .run_all import run_all_pipeline
from .tl_loaders import find_boss_preset

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov"}


def list_input_videos(input_dir: Path) -> list[Path]:
    """input_dir 配下（サブフォルダ含む）の動画ファイルをソートして返す。"""
    if not input_dir.exists():
        return []
    found = [p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    return sorted(found, key=lambda p: str(p))


def find_video_artifacts(video_path: Path, output_root: Path, db_dir: Path, work_dir: Path) -> dict:
    """指定動画の既存解析済み CSV / JSON / ui.csv を探してまとめる。"""
    stem = video_path.stem
    detail_dir = output_root / stem / "02_詳細版"
    if not detail_dir.exists():
        detail_dir = output_root / "02_詳細版"
    battle_csvs: list[tuple[int, Path]] = []
    cards_dbs: dict[int, Path] = {}
    opening_jsons: dict[int, Path] = {}

    ui_csv, battles = lookup(video_path, detail_dir, work_dir)
    for b in battles:
        cand = detail_dir / f"{stem}_b{b}_ex_candidates.csv"
        if not cand.exists() and stem == "source_video":
            cand = detail_dir / f"battle{b}_ex_candidates.csv"
        if not cand.exists():
            break
        battle_csvs.append((b, cand))

        cdb = db_dir / f"{stem}_cards_b{b}.json"
        if not cdb.exists() and stem == "source_video":
            cdb = db_dir / f"cards_b{b}.json"
        if cdb.exists():
            cards_dbs[b] = cdb

        oj = db_dir / f"{stem}_opening_b{b}.json"
        if not oj.exists() and stem == "source_video":
            oj = db_dir / f"opening_b{b}.json"
        if oj.exists():
            opening_jsons[b] = oj

    def _pick(name_prefixed: str, name_fallback: str = "") -> Optional[Path]:
        p1 = db_dir / name_prefixed
        if p1.exists():
            return p1
        if name_fallback:
            p2 = db_dir / name_fallback
            if p2.exists():
                return p2
        return None

    return {
        "battle_csvs": battle_csvs,
        "cards_dbs": cards_dbs,
        "opening_jsons": opening_jsons,
        "ui_csv": ui_csv,
        "boss_hp_json": _pick(f"{stem}_boss_hp.json", "source_video_boss_hp.json" if stem == "source_video" else ""),
        "groggy_json": _pick(f"{stem}_groggy.json"),
        "targets_json": _pick(f"{stem}_targets.json", "targets.json" if stem == "source_video" else ""),
        "label_overrides_json": _pick(
            f"{stem}_label_overrides.json", "label_overrides.json" if stem == "source_video" else ""
        ),
        "short_names_json": _pick("students_short_names.json", "students.json"),
    }


def _choose_video(videos: list[Path], input_dir: Path) -> Optional[Path]:
    if not videos:
        print(f"動画が見つかりません: {input_dir}")
        return None
    print("\n--- 対象動画を選択 ---")
    for i, vp in enumerate(videos, start=1):
        try:
            rel = vp.relative_to(input_dir)
        except ValueError:
            rel = vp.name
        print(f"  {i}. {rel}")
    raw = input("番号を入力（空で戻る）: ").strip()
    if not raw:
        return None
    try:
        idx = int(raw)
        if 1 <= idx <= len(videos):
            return videos[idx - 1]
    except ValueError:
        pass
    print("不正な番号です。")
    return None


def resolve_project_root(tl_root: Path, project_root: Optional[Path] = None) -> Path:
    """単独リポジトリ構成(BlueArchive-TL直下)と親フォルダ構成の両方で入出力ルートを自動解決する。"""
    if project_root is not None:
        return project_root.resolve()
    parent_input = tl_root.parent / "input"
    local_input = tl_root / "input"
    if parent_input.exists() and any(p.is_file() and p.suffix.lower() in VIDEO_EXTS for p in parent_input.rglob("*")):
        return tl_root.parent
    if local_input.exists():
        return tl_root
    if parent_input.exists():
        return tl_root.parent
    return tl_root


def interactive_menu(project_root: Optional[Path] = None) -> None:
    tl_root = Path(__file__).resolve().parents[1]
    proj_root = resolve_project_root(tl_root, project_root)
    input_dir = proj_root / "input"
    output_root = proj_root / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    db_dir = tl_root / "database"
    work_dir = load_config(tl_root / "config.json").work_dir

    while True:
        print("\n========================================")
        print("  BlueArchive-TL 実行メニュー")
        print("========================================")
        print("  1. 動画を最初から一括解析（プロファイル自動判定・下書きTL＋確認画像＋グロッキー＋自動検算）")
        print("  2. 解析済みデータから完成版 Discord TL を出力（正式名／略称・ボス名省略対応）")
        print("  3. 出力フォルダのファイル一覧を表示")
        print("  4. 動作チェック（pytest 実行）")
        print("  5. AI軽量版（画像1枚・最大3件）")
        print("  6. AI高精度版（全選択候補・各5時点）")
        print("  7. AI回答の検証・別の下書きを作成（途中でも可）")
        print("  8. 原寸1:1ドアップ確認シートを作成（バフ先・リオ複製確認用）")
        print("  0. 終了")
        choice = input("番号を選択してください: ").strip()

        if choice == "0":
            print("終了します。")
            break

        if choice == "1":
            vp = _choose_video(list_input_videos(input_dir), input_dir)
            if vp is None:
                continue
            print(f"\n一括解析を開始します: {vp.name}")
            res = run_all_pipeline(
                vp,
                config_path=tl_root / "config.json",
                output_root=output_root,
                db_dir=db_dir,
            )
            print("\n一括解析が完了しました！")
            print(f"  検出凸数: {res['battles']}")
            print(f"  下書きTL: {res['out_tl']}")
            print(f"  自動検算: {res['out_audit']}")

        elif choice == "2":
            vp = _choose_video(list_input_videos(input_dir), input_dir)
            if vp is None:
                continue
            art = find_video_artifacts(vp, output_root, db_dir, work_dir)
            if not art["battle_csvs"] or art["ui_csv"] is None:
                print("先にメニュー 1 で動画の一括解析を実行してください。")
                continue
            preset = find_boss_preset(vp.stem)
            default_omit = ",".join(preset.get("omit_targets", [])) if preset else ""
            if preset:
                print(f"  [自動判定ボス] {preset['name']}（省略候補: {default_omit}）")
            use_short = input("生徒名を略称で出力しますか？ (y/N): ").strip().lower() == "y"
            use_dec = input("コストを小数点1位まで表示しますか？ (Y/n): ").strip().lower() != "n"
            boss_omit = input(
                f"()を省略するボス本体名（Enterで自動: {default_omit or 'なし'}）: "
            ).strip() or default_omit
            hide_raw = input("行ごと省略する構え名（例: ドレスヒナ[構え] / 空で省略なし）: ").strip()

            suffix = "_final_short_TL.txt" if use_short else "_final_TL.txt"
            out_dir = output_root / vp.stem / "01_最終TL"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{vp.stem}{suffix}"
            export_draft_txt(
                art["battle_csvs"],
                art["ui_csv"],
                out_path,
                source_label=vp.name,
                cards_dbs=art["cards_dbs"],
                students_json=art["short_names_json"] if use_short else None,
                targets_json=art["targets_json"],
                label_overrides_json=art["label_overrides_json"],
                timer_search_frames=60,
                out_format="discord",
                include_cost_drop_missed=True,
                drop_match_window=120,
                time_anchor="release",
                opening_jsons=art["opening_jsons"],
                boss_hp_json=art["boss_hp_json"],
                groggy_json=art["groggy_json"],
                omit_targets={x.strip() for x in boss_omit.split(",") if x.strip()} if boss_omit else None,
                hide_students={x.strip() for x in hide_raw.split(",") if x.strip()} if hide_raw else None,
                use_short_names=use_short,
                decimal_cost=use_dec,
            )
            print(f"\n完成版 Discord TL を保存しました:\n  {out_path}")

        elif choice in ("5","6","7"):
            from .ai_review import make, preview
            vp = _choose_video(list_input_videos(input_dir), input_dir)
            if vp is None:
                continue
            art = find_video_artifacts(vp, output_root, db_dir, work_dir)
            if not art["battle_csvs"] or art["ui_csv"] is None:
                print("先にメニュー1で解析してください。")
                continue
            out = output_root / vp.stem
            try:
                if choice == "7":
                    packs = sorted((out/"04_AI確認").glob("*/packet.json"),
                                   key=lambda f:f.stat().st_mtime,reverse=True)
                    for i,f in enumerate(packs,1):
                        print(i, f.parent.name)
                    if not packs:
                        print("先に5か6で画像を作成してください。")
                        continue
                    n = int(input("取り込むセットの番号: "))
                    if not 1 <= n <= len(packs):
                        continue
                    path,count,left = preview(vp,out,art,packs[n-1].parent)
                    print(f"回答 {count}件 / 要確認 {left}件（未回答含む） 保存先 {path}")
                else:
                    page = int(input("ページ番号（先頭は1、空欄で1）: ") or 1) if choice=="5" else 1
                    path = make(vp,out,art,"lite" if choice=="5" else "full",page)
                    print(f"保存先 {path}")
                    print("同番号のJPGとTXTの本文をAIへ渡し、回答を回答フォルダに001.json等で保存。自動送信なし。")
            except (OSError,ValueError,KeyError,TypeError) as exc:
                print(f"処理を中断しました。 {exc}")

        elif choice == "3":
            if not output_root.exists():
                print(f"出力フォルダが見つかりません: {output_root}")
                continue
            video_dirs = sorted(p for p in output_root.iterdir() if p.is_dir())
            for vd in video_dirs:
                print(f"\n=== {vd.name} ===")
                final_dir = vd / "01_最終TL"
                target_dir = final_dir if final_dir.exists() else vd
                files = sorted(p.name for p in target_dir.iterdir() if p.is_file())
                for name in files[:15]:
                    print(f"  - {name}")
                if len(files) > 15:
                    print(f"  ... 他 {len(files) - 15} 件")

        elif choice == "4":
            print("\npytest を実行します...")
            subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(tl_root), check=False)

        elif choice == "8":
            from .recognition.closeup_sheet import export_closeup_sheets

            vp = _choose_video(list_input_videos(input_dir), input_dir)
            if vp is None:
                continue
            art = find_video_artifacts(vp, output_root, db_dir, work_dir)
            if not art["battle_csvs"] or art["ui_csv"] is None:
                print("先にメニュー 1 で解析してください。")
                continue
            img_dir = output_root / vp.stem / "03_確認用画像"
            total = 0
            for bid, csv_p in art["battle_csvs"]:
                paths = export_closeup_sheets(
                    vp,
                    csv_p,
                    art["ui_csv"],
                    img_dir,
                    battle_id=bid,
                    cards_db_json=art["cards_dbs"].get(bid),
                    label_overrides_json=art["label_overrides_json"],
                )
                total += len(paths)
            print(f"\n原寸1:1ドアップ確認シートを {total} 枚生成しました:\n  {img_dir}")

        else:
            print("0〜8 の番号を入力してください。")


if __name__ == "__main__":
    interactive_menu()
