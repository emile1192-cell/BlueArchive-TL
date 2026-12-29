"""Python標準 tkinter 製のシンプルGUI（追加ライブラリ不要・オフライン完結）。"""
from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Optional

from .ai_review import make as ai_make, preview as ai_preview
from .config import load_config
from .export_tl import export_draft_txt
from .menu import find_video_artifacts, list_input_videos, resolve_project_root
from .recognition.closeup_sheet import export_closeup_sheets
from .run_all import run_all_pipeline
from .tl_loaders import find_boss_preset, load_boss_presets

VERSION = "v1.3.1-beta"


class _QueueLogHandler(logging.Handler):
    def __init__(self, q: queue.Queue[str]) -> None:
        super().__init__()
        self.q = q

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.q.put(self.format(record))
        except Exception:
            pass


class BlueArchiveTLApp:
    def __init__(self, root: tk.Tk, project_root: Optional[Path] = None) -> None:
        self.root = root
        self.tl_root = Path(__file__).resolve().parents[1]
        self.proj_root = resolve_project_root(self.tl_root, project_root)
        self.input_dir = self.proj_root / "input"
        self.output_root = self.proj_root / "output"
        self.db_dir = self.tl_root / "database"
        self.work_dir = load_config(self.tl_root / "config.json").work_dir
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_root.mkdir(parents=True, exist_ok=True)

        self.videos: list[Path] = []
        self.boss_presets = load_boss_presets(self.db_dir / "bosses.json")
        self.busy = False
        self.log_q: queue.Queue[str] = queue.Queue()

        self.root.title(f"BlueArchive-TL {VERSION}")
        self.root.geometry("760x620")
        self.root.minsize(680, 540)

        self._build_ui()
        self._refresh_videos()
        self._setup_logging()
        self.root.after(150, self._poll_logs)

    def _setup_logging(self) -> None:
        handler = _QueueLogHandler(self.log_q)
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.INFO)

    def _build_ui(self) -> None:
        pad = {"padx": 10, "pady": 6}
        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)
        ttk.Label(top, text=f"BlueArchive-TL {VERSION}", font=("Meiryo UI", 13, "bold")).pack(side="left")
        ttk.Label(top, text="ローカルPython解析 ＋ 無料版AI連携", foreground="#555").pack(side="left", padx=12)

        # 動画選択
        vf = ttk.LabelFrame(self.root, text="1. 対象動画（input フォルダ）")
        vf.pack(fill="x", **pad)
        row1 = ttk.Frame(vf)
        row1.pack(fill="x", padx=8, pady=6)
        self.video_var = tk.StringVar()
        self.video_combo = ttk.Combobox(row1, textvariable=self.video_var, state="readonly")
        self.video_combo.pack(side="left", fill="x", expand=True)
        self.video_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_boss_from_video())
        ttk.Button(row1, text="再読込", width=8, command=self._refresh_videos).pack(side="left", padx=4)
        ttk.Button(row1, text="inputを開く", width=12, command=lambda: self._open_dir(self.input_dir)).pack(side="left")

        row2 = ttk.Frame(vf)
        row2.pack(fill="x", padx=8, pady=(0, 6))
        ttk.Label(row2, text=f"対象ボス（全{len(self.boss_presets)}種対応）:").pack(side="left")
        self.boss_var = tk.StringVar(value="自動判定")
        boss_names = ["自動判定"] + [b["name"] for b in self.boss_presets]
        self.boss_combo = ttk.Combobox(row2, textvariable=self.boss_var, values=boss_names, state="readonly", width=18)
        self.boss_combo.pack(side="left", padx=6)
        self.boss_combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_boss_preset())
        self.boss_hint_var = tk.StringVar(value="動画名からボスを自動判定します")
        ttk.Label(row2, textvariable=self.boss_hint_var, foreground="#555").pack(side="left", padx=6)

        # ステップ1 & ステップ2
        act = ttk.LabelFrame(self.root, text="2. 解析 ＆ 無料版AI確認パック")
        act.pack(fill="x", **pad)
        r_a = ttk.Frame(act)
        r_a.pack(fill="x", padx=8, pady=6)
        self.btn_run_all = ttk.Button(r_a, text="① 動画を最初から一括解析", command=self._on_run_all)
        self.btn_run_all.pack(side="left", padx=4)
        ttk.Label(r_a, text="AI軽量版ページ:").pack(side="left", padx=(14, 2))
        self.page_var = tk.StringVar(value="1")
        ttk.Spinbox(r_a, from_=1, to=99, width=4, textvariable=self.page_var).pack(side="left")
        self.btn_ai_lite = ttk.Button(r_a, text="⑤ AI軽量版作成", command=lambda: self._on_ai_make("lite"))
        self.btn_ai_lite.pack(side="left", padx=4)
        self.btn_ai_full = ttk.Button(r_a, text="⑥ AI高精度版", command=lambda: self._on_ai_make("full"))
        self.btn_ai_full.pack(side="left", padx=4)
        self.btn_ai_merge = ttk.Button(r_a, text="⑦ AI回答を取り込む", command=self._on_ai_preview)
        self.btn_ai_merge.pack(side="left", padx=4)

        # ステップ3: Discord TL出力
        exp = ttk.LabelFrame(self.root, text="3. 完成版 Discord TL 出力")
        exp.pack(fill="x", **pad)
        r_e = ttk.Frame(exp)
        r_e.pack(fill="x", padx=8, pady=6)
        self.short_var = tk.BooleanVar(value=False)
        self.decimal_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r_e, text="略称で出力", variable=self.short_var).pack(side="left", padx=4)
        ttk.Checkbutton(r_e, text="小数コスト(9.9)", variable=self.decimal_var).pack(side="left", padx=4)
        ttk.Label(r_e, text="()省略ボス名:").pack(side="left", padx=(10, 2))
        self.omit_var = tk.StringVar(value="")
        ttk.Entry(r_e, textvariable=self.omit_var, width=16).pack(side="left", padx=2)
        self.btn_export = ttk.Button(r_e, text="② Discord TL 出力", command=self._on_export_discord)
        self.btn_export.pack(side="right", padx=4)

        # 便利ツールバー
        util = ttk.Frame(self.root)
        util.pack(fill="x", padx=10, pady=2)
        ttk.Button(util, text="outputフォルダを開く", command=lambda: self._open_dir(self.output_root)).pack(side="left", padx=4)
        self.btn_closeup = ttk.Button(util, text="⑧ 原寸ドアップ確認シート作成", command=self._on_closeup_sheets)
        self.btn_closeup.pack(side="left", padx=4)
        self.btn_test = ttk.Button(util, text="④ 動作チェック (pytest)", command=self._on_pytest)
        self.btn_test.pack(side="left", padx=4)
        self.status_var = tk.StringVar(value="待機中")
        ttk.Label(util, textvariable=self.status_var, foreground="#0b5394").pack(side="right", padx=6)

        # ログ表示
        lf = ttk.LabelFrame(self.root, text="実行ログ")
        lf.pack(fill="both", expand=True, **pad)
        self.log_box = scrolledtext.ScrolledText(lf, height=16, state="disabled", font=("Consolas", 9))
        self.log_box.pack(fill="both", expand=True, padx=6, pady=6)

        self._action_buttons = [
            self.btn_run_all, self.btn_ai_lite, self.btn_ai_full,
            self.btn_ai_merge, self.btn_export, self.btn_closeup, self.btn_test,
        ]

    def _log(self, msg: str) -> None:
        self.log_q.put(msg)

    def _poll_logs(self) -> None:
        try:
            while True:
                line = self.log_q.get_nowait()
                self.log_box.configure(state="normal")
                self.log_box.insert("end", line + "\n")
                self.log_box.see("end")
                self.log_box.configure(state="disabled")
        except queue.Empty:
            pass
        self.root.after(150, self._poll_logs)

    def _set_busy(self, busy: bool, status: str) -> None:
        self.busy = busy
        state = "disabled" if busy else "normal"
        for b in self._action_buttons:
            b.configure(state=state)
        self.status_var.set(status)

    def _refresh_videos(self) -> None:
        self.videos = list_input_videos(self.input_dir)
        names = [v.name for v in self.videos]
        self.video_combo["values"] = names
        if names and self.video_var.get() not in names:
            self.video_var.set(names[0])
        elif not names:
            self.video_var.set("")
        self._sync_boss_from_video()
        self._log(f"[更新] input フォルダの動画: {len(names)} 件")

    def _active_boss_preset(self) -> Optional[dict]:
        chosen = self.boss_var.get()
        if chosen and chosen != "自動判定":
            return find_boss_preset(chosen, self.boss_presets)
        vname = self.video_var.get()
        return find_boss_preset(vname, self.boss_presets) if vname else None

    def _sync_boss_from_video(self) -> None:
        if self.boss_var.get() == "自動判定":
            self._apply_boss_preset()

    def _apply_boss_preset(self) -> None:
        preset = self._active_boss_preset()
        if preset:
            omit = ",".join(preset.get("omit_targets", []))
            self.omit_var.set(omit)
            gimmicks = "・".join(preset.get("gimmick_targets", []))
            self.boss_hint_var.set(f"判定: {preset['name']}" + (f"（ギミック: {gimmicks}）" if gimmicks else ""))
        else:
            self.boss_hint_var.set("自動判定なし（手動でボス選択可）")

    def _selected_video(self) -> Optional[Path]:
        name = self.video_var.get()
        for v in self.videos:
            if v.name == name:
                return v
        messagebox.showwarning("動画未選択", "input フォルダに .mp4 動画を入れて「再読込」を押してください。")
        return None

    def _open_dir(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(str(path))
        else:
            self._log(f"フォルダパス: {path}")

    def _run_bg(self, label: str, fn) -> None:
        if self.busy:
            return
        self._set_busy(True, f"実行中: {label}")
        self._log(f"\n=== {label} を開始します ===")

        def worker() -> None:
            try:
                fn()
                self.root.after(0, lambda: self._set_busy(False, f"完了: {label}"))
            except Exception as exc:
                err_msg = f"[エラー] {label}: {exc}"
                self._log(err_msg)
                self.root.after(0, lambda: self._set_busy(False, "エラーで中断"))
                self.root.after(0, lambda: messagebox.showerror("エラー", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_run_all(self) -> None:
        vp = self._selected_video()
        if not vp:
            return

        def task() -> None:
            res = run_all_pipeline(
                vp,
                config_path=self.tl_root / "config.json",
                output_root=self.output_root,
                db_dir=self.db_dir,
            )
            self._log(f"完了！ 検出凸数={res['battles']}")
            self._log(f"  下書きTL: {res['out_tl']}")
            self._log(f"  自動検算: {res['out_audit']}")

        self._run_bg(f"一括解析 ({vp.name})", task)

    def _on_ai_make(self, mode: str) -> None:
        vp = self._selected_video()
        if not vp:
            return
        try:
            page = max(1, int(self.page_var.get())) if mode == "lite" else 1
        except ValueError:
            page = 1

        def task() -> None:
            art = find_video_artifacts(vp, self.output_root, self.db_dir, self.work_dir)
            if not art["battle_csvs"] or art["ui_csv"] is None:
                raise RuntimeError("先に「① 動画を最初から一括解析」を実行してください。")
            out = self.output_root / vp.stem
            preset = self._active_boss_preset()
            bname = preset["name"] if preset else ""
            path = ai_make(vp, out, art, mode, page, boss_name=bname)
            self._log(f"AI確認パックを作成しました: {path}")
            self._log("同番号の JPG と TXT を無料版 ChatGPT / Gemini に貼り、返答JSONを「回答」フォルダに保存してください。")

        self._run_bg(f"AI確認パック作成 ({mode})", task)

    def _on_ai_preview(self) -> None:
        vp = self._selected_video()
        if not vp:
            return
        ai_dir = self.output_root / vp.stem / "04_AI確認"
        packs = sorted(ai_dir.glob("*/packet.json"), key=lambda f: f.stat().st_mtime, reverse=True) if ai_dir.exists() else []
        if not packs:
            messagebox.showinfo("案内", "先に「⑤ AI軽量版作成」または「⑥ AI高精度版」を実行してください。")
            return
        target_pack = packs[0].parent

        def task() -> None:
            art = find_video_artifacts(vp, self.output_root, self.db_dir, self.work_dir)
            out = self.output_root / vp.stem
            dest, count, left = ai_preview(vp, out, art, target_pack)
            self._log(f"AI回答を取り込みました: 回答 {count}件 / 要確認 {left}件")
            self._log(f"  保存先: {dest}")

        self._run_bg("AI回答取り込み", task)

    def _on_export_discord(self) -> None:
        vp = self._selected_video()
        if not vp:
            return
        use_short = self.short_var.get()
        use_dec = self.decimal_var.get()
        omit_raw = self.omit_var.get().strip()
        omit_targets = [x.strip() for x in omit_raw.split(",") if x.strip()] if omit_raw else []

        def task() -> None:
            art = find_video_artifacts(vp, self.output_root, self.db_dir, self.work_dir)
            if not art["battle_csvs"] or art["ui_csv"] is None:
                raise RuntimeError("先に「① 動画を最初から一括解析」を実行してください。")
            out_dir = self.output_root / vp.stem / "01_最終TL"
            out_dir.mkdir(parents=True, exist_ok=True)
            suffix = "_final_short_TL.txt" if use_short else "_final_TL.txt"
            out_path = out_dir / f"{vp.stem}{suffix}"
            export_draft_txt(
                art["battle_csvs"],
                art["ui_csv"],
                out_path,
                source_label=vp.name,
                cards_dbs=art["cards_dbs"],
                students_json=art["short_names_json"],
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
                omit_targets=omit_targets,
                use_short_names=use_short,
                decimal_cost=use_dec,
            )
            self._log(f"Discord TL を出力しました: {out_path}")

        self._run_bg("Discord TL 出力", task)

    def _on_closeup_sheets(self) -> None:
        vp = self._selected_video()
        if not vp:
            return

        def task() -> None:
            art = find_video_artifacts(vp, self.output_root, self.db_dir, self.work_dir)
            if not art["battle_csvs"] or art["ui_csv"] is None:
                raise RuntimeError("先に「① 動画を最初から一括解析」を実行してください。")
            img_dir = self.output_root / vp.stem / "03_確認用画像"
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
                for p in paths:
                    self._log(f"  生成: {p.name}")
            self._log(f"原寸1:1ドアップ確認シートを {total} 枚生成しました -> {img_dir}")

        self._run_bg(f"原寸ドアップ確認シート ({vp.name})", task)

    def _on_pytest(self) -> None:
        def task() -> None:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=str(self.tl_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.stdout:
                self._log(proc.stdout.strip())
            if proc.stderr:
                self._log(proc.stderr.strip())
            if proc.returncode != 0:
                raise RuntimeError(f"pytest がエラー終了しました (code={proc.returncode})")

        self._run_bg("動作チェック (pytest)", task)


def main() -> None:
    root = tk.Tk()
    BlueArchiveTLApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
