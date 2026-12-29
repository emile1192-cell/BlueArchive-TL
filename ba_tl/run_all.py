"""任意の動画ファイル1本に対して、全フレームUI認識〜下書きTL・自動検算まで一括実行する。

動画名プレフィックスで出力ファイルを自動分離するため、別ボス動画を何本入れても
過去の成果物を上書きしない。既存のラベル済み cards_bN.json がある場合もラベルを保護する。
"""
import argparse
import csv
import json
from pathlib import Path
from typing import Optional
from .audit_tl import audit_battle, write_audit_report
from .config import load_config
from .export_tl import export_draft_txt
from .logging_setup import setup_logging
from .pipeline import run_stage
from .recognition.boss_hp import BossHPCollector, export_boss_hp_sheet
from .recognition.ex_candidates import load_ui_rows
from .recognition.frame_batch import run_frame_callbacks
from .recognition.groggy import GroggyCollector, detect_groggy_for_video
from .recognition.opening_skills import OpeningCollector, extract_opening_skills
from .recognition.run_cards import run_card_tracking_multi
from .recognition.student_cards import GalleryCollector, build_gallery
from .recognition.viewport import auto_select_profiles

_ORIG_BUILD_GALLERY = build_gallery
_ORIG_EXTRACT_OPENING = extract_opening_skills
_ORIG_EXPORT_BOSS_HP = export_boss_hp_sheet
_ORIG_DETECT_GROGGY = detect_groggy_for_video


from .review import read, begin, complete, restore
from shutil import copy2


def backup(path):
    if path.exists():
        dest = path.with_name(path.name + ".bak." + str(path.stat().st_mtime_ns))
        if not dest.exists():
            copy2(path, dest)


def load_segments(segments_csv: Path) -> list[dict]:
    with segments_csv.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run_all_pipeline(
    video_path: Path,
    *,
    config_path: Path = Path("config.json"),
    ui_profile: Optional[Path] = None,
    card_profile: Optional[Path] = None,
    output_root: Path = Path("../output"),
    db_dir: Path = Path("database"),
    students_json: Optional[Path] = None,
    targets_json: Optional[Path] = None,
    label_overrides_json: Optional[Path] = None,
    time_anchor: str = "release",
    out_format: str = "draft",
    force_ui: bool = False,
) -> dict:
    video_path = video_path.resolve(strict=True)
    stem = video_path.stem
    cfg = load_config(config_path)
    setup_logging(cfg.work_dir / "logs")

    # 0. プロファイル未指定時は解像度・アスペクト比・時計スコアから自動選択
    auto_profile_info: Optional[dict] = None
    if ui_profile is None or card_profile is None:
        profiles_dir = Path(__file__).resolve().parents[1] / "profiles"
        auto_ui, auto_card, auto_profile_info = auto_select_profiles(video_path, profiles_dir)
        ui_profile = ui_profile or auto_ui
        card_profile = card_profile or auto_card

    # 1. 全フレームUI認識（キャッシュがあれば再利用）
    rec_dir = run_stage("recognize", video_path, cfg, force=force_ui, profile=ui_profile)
    ui_csv = rec_dir / "ui.csv"
    segments_csv = rec_dir / "segments.csv"
    segments = load_segments(segments_csv)

    video_out_dir = output_root / stem
    dir_final = video_out_dir / "01_最終TL"
    dir_detail = video_out_dir / "02_詳細版"
    dir_img = video_out_dir / "03_確認用画像"
    dir_final.mkdir(parents=True, exist_ok=True)
    dir_detail.mkdir(parents=True, exist_ok=True)
    dir_img.mkdir(parents=True, exist_ok=True)
    db_dir.mkdir(parents=True, exist_ok=True)

    record, digest = begin(dir_detail, rec_dir, db_dir, stem)
    summary = rec_dir / "summary.json"
    battle_csvs: list[tuple[int, Path]] = []
    cards_dbs: dict[int, Path] = {}
    opening_jsons: dict[int, Path] = {}
    galleries: list[Path] = []
    opening_pngs: list[Path] = []

    # 2. 全凸一括カード追跡（動画1パス走査で複数凸の重複デコードを削減）
    battle_specs = [
        (int(seg["battle"]), int(seg["start_frame"]), int(seg["end_frame"]), f"{stem}_b{int(seg['battle'])}_ex_candidates")
        for seg in segments
    ]
    tracked_by_battle = run_card_tracking_multi(video_path, ui_csv, card_profile, dir_detail, battle_specs)

    # 3〜4.5. 全凸のカードギャラリー・開始スキル・ボスHP・グロッキーを『動画1パス走査』で一括収集
    # （単体テスト等で個別関数がモック差し替えされている場合は通常呼び出しへフォールバック）
    use_single_pass = (
        build_gallery is _ORIG_BUILD_GALLERY
        and extract_opening_skills is _ORIG_EXTRACT_OPENING
        and export_boss_hp_sheet is _ORIG_EXPORT_BOSS_HP
        and detect_groggy_for_video is _ORIG_DETECT_GROGGY
    )
    hp_png = dir_img / f"{stem}_boss_hp_sheet.png"
    hp_json = db_dir / f"{stem}_boss_hp.json"
    groggy_json = db_dir / f"{stem}_groggy.json"

    if use_single_pass:
        callbacks_by_frame: dict[int, list] = {}

        def _register(collector) -> None:
            for fi in collector.needed_frames:
                callbacks_by_frame.setdefault(fi, []).append(collector.on_frame)

        gallery_plans: list[tuple[int, Optional[GalleryCollector], Path, Path, list]] = []
        opening_plans: list[tuple[int, OpeningCollector, Path, Path]] = []

        for seg in segments:
            bid = int(seg["battle"])
            s_f = int(seg["start_frame"])
            csv_p = tracked_by_battle[bid][2]
            battle_csvs.append((bid, csv_p))

            gallery_png = dir_img / f"{stem}_b{bid}_cards_gallery.png"
            db_json = db_dir / f"{stem}_cards_b{bid}.json"
            backup(db_json)
            saved_labels = read(db_json)["cards"] if db_json.exists() else []
            g_col: Optional[GalleryCollector] = None
            try:
                g_col = GalleryCollector(video_path, csv_p, card_profile, gallery_png, db_json, summary=summary)
                _register(g_col)
            except ValueError as exc:
                if str(exc) != "slot_selected_start イベントがありません。":
                    raise
                if db_json.exists():
                    db_json.write_text('{"cards":[]}', encoding="utf-8")
            gallery_plans.append((bid, g_col, gallery_png, db_json, saved_labels))

            open_png = dir_img / f"{stem}_b{bid}_opening_skills.png"
            open_json = db_dir / f"{stem}_opening_b{bid}.json"
            backup(open_json)
            o_col = OpeningCollector(
                video_path,
                csv_p,
                card_profile,
                s_f,
                open_png,
                open_json,
                summary=summary,
            )
            _register(o_col)
            opening_plans.append((bid, o_col, open_png, open_json))

        hp_col: Optional[BossHPCollector] = None
        groggy_col: Optional[GroggyCollector] = None
        if segments:
            hp_col = BossHPCollector(video_path, segments_csv, hp_png, hp_json)
            _register(hp_col)
            groggy_col = GroggyCollector(video_path, segments_csv, ui_csv, groggy_json, ui_profile_path=ui_profile)
            _register(groggy_col)

        # 全コレクタの必要フレームを1回のマルチスレッドデコードで供給
        run_frame_callbacks(video_path, callbacks_by_frame)

        for bid, g_col, gallery_png, db_json, saved_labels in gallery_plans:
            if g_col is not None:
                try:
                    g_col.finalize()
                    restore(db_json, saved_labels)
                    cards_dbs[bid] = db_json
                    galleries.append(gallery_png)
                except ValueError as exc:
                    if str(exc) != "slot_selected_start イベントがありません。":
                        raise
                    if db_json.exists():
                        db_json.write_text('{"cards":[]}', encoding="utf-8")

        for bid, o_col, open_png, open_json in opening_plans:
            o_col.finalize(cards_db_json=cards_dbs.get(bid))
            opening_jsons[bid] = open_json
            opening_pngs.append(open_png)

        if hp_col is not None:
            hp_col.finalize()
        if groggy_col is not None:
            groggy_col.finalize()
    else:
        for seg in segments:
            bid = int(seg["battle"])
            s_f = int(seg["start_frame"])
            csv_p = tracked_by_battle[bid][2]
            battle_csvs.append((bid, csv_p))

            gallery_png = dir_img / f"{stem}_b{bid}_cards_gallery.png"
            db_json = db_dir / f"{stem}_cards_b{bid}.json"
            backup(db_json)
            saved_labels = read(db_json)["cards"] if db_json.exists() else []
            try:
                build_gallery(video_path, csv_p, card_profile, gallery_png, db_json, summary=summary)
                restore(db_json, saved_labels)
                cards_dbs[bid] = db_json
                galleries.append(gallery_png)
            except ValueError as exc:
                if str(exc) != "slot_selected_start イベントがありません。":
                    raise
                if db_json.exists():
                    db_json.write_text('{"cards":[]}', encoding="utf-8")

            open_png = dir_img / f"{stem}_b{bid}_opening_skills.png"
            open_json = db_dir / f"{stem}_opening_b{bid}.json"
            backup(open_json)
            extract_opening_skills(
                video_path,
                csv_p,
                card_profile,
                s_f,
                open_png,
                open_json,
                cards_db_json=cards_dbs.get(bid),
                summary=summary,
            )
            opening_jsons[bid] = open_json
            opening_pngs.append(open_png)

        if segments:
            export_boss_hp_sheet(video_path, segments_csv, hp_png, hp_json)
            detect_groggy_for_video(video_path, segments_csv, ui_csv, groggy_json, ui_profile_path=ui_profile)

    # Unreviewed selections go into a separate file, never overwrite manual targets.
    template = {"targets": {
        row["event_id"]: {"target": "", "frame": int(row["frame_first"]), "battle": bid}
        for bid, _, _, _ in battle_specs
        for row in tracked_by_battle[bid][0]
        if row["observation_kind"] == "slot_selected_start"
    }}
    (dir_detail / f"{stem}_targets.template.json").write_text(
        json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. TL出力
    out_tl = dir_final / (f"{stem}_final_TL.txt" if out_format == "discord" else f"{stem}_draft_TL.txt")
    export_draft_txt(
        battle_csvs,
        ui_csv,
        out_tl,
        source_label=video_path.name,
        cards_dbs=cards_dbs,
        students_json=students_json,
        targets_json=targets_json,
        label_overrides_json=label_overrides_json,
        timer_search_frames=60,
        out_format=out_format,
        include_cost_drop_missed=True,
        drop_match_window=120,
        time_anchor=time_anchor,
        opening_jsons=opening_jsons,
        boss_hp_json=hp_json if hp_json.exists() else None,
        groggy_json=groggy_json if groggy_json.exists() else None,
    )

    # 6. 自動検算レポート
    ui_rows = load_ui_rows(ui_csv)
    audit_results = [
        audit_battle(
            bid,
            csv_p,
            ui_rows,
            cards_db=cards_dbs.get(bid),
            label_overrides_json=label_overrides_json,
        )
        for bid, csv_p in battle_csvs
    ]
    out_audit = dir_detail / f"{stem}_audit_report.md"
    write_audit_report(audit_results, out_audit, source_label=video_path.name)

    complete(record, digest, rec_dir, battle_csvs)
    return {
        "video": str(video_path),
        "video_out_dir": str(video_out_dir),
        "rec_dir": str(rec_dir),
        "battles": len(battle_csvs),
        "out_tl": str(out_tl),
        "out_audit": str(out_audit),
        "galleries": [str(p) for p in galleries],
        "opening_pngs": [str(p) for p in opening_pngs],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="動画1本からTL下書き・確認画像・自動検算を一括生成")
    ap.add_argument("video", type=Path, help="解析対象の動画パス（例: ..\\input\\binah.mp4）")
    ap.add_argument("--config", type=Path, default=Path("config.json"))
    ap.add_argument("--ui-profile", type=Path, default=None, help="未指定時は解像度・余白から自動選択")
    ap.add_argument("--card-profile", type=Path, default=None, help="未指定時は解像度・余白から自動選択")
    ap.add_argument("--output-root", type=Path, default=Path("../output"))
    ap.add_argument("--db-dir", type=Path, default=Path("database"))
    ap.add_argument("--students-json", type=Path, default=None)
    ap.add_argument("--targets-json", type=Path, default=None)
    ap.add_argument("--label-overrides-json", type=Path, default=None)
    ap.add_argument("--time-anchor", choices=("start", "release"), default="release")
    ap.add_argument("--format", choices=("draft", "discord"), default="draft")
    ap.add_argument("--force-ui", action="store_true")
    args = ap.parse_args()

    res = run_all_pipeline(
        args.video,
        config_path=args.config,
        ui_profile=args.ui_profile,
        card_profile=args.card_profile,
        output_root=args.output_root,
        db_dir=args.db_dir,
        students_json=args.students_json,
        targets_json=args.targets_json,
        label_overrides_json=args.label_overrides_json,
        time_anchor=args.time_anchor,
        out_format=args.format,
        force_ui=args.force_ui,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
