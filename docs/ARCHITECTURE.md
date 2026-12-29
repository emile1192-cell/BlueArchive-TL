# BlueArchive-TL コード構成ガイド（修正・拡張用マップ）

後日「どこを直せば何が変わるか」をすぐ見つけられるように、処理順に沿ってモジュール責務を整理しています。

## 全体処理フロー（実行順）

```
[動画 .mp4]
  │
  ├─ 0. 入口・メニュー
  │     ├─ ../run_menu.bat / ba_tl/menu.py     対話式メニュー（番号選択で一括解析・Discord出力）
  │     └─ ba_tl/run_all.py                    ワンコマンド全自動パイプライン
  │
  ├─ 1. 画面正規化・プロファイル自動選択
  │     └─ ba_tl/recognition/viewport.py       720p/1440p/iPad(4:3)/スマホ(20:9)正規化・最適プロファイル自動判定
  │
  ├─ 2. 全フレーム UI 認識（キャッシュ付き）
  │     ├─ ba_tl/frame_index.py / video.py     PTS時刻インデックス生成・動画デコード
  │     ├─ ba_tl/recognition/run.py            全フレーム認識ループ・ui.csv / segments.csv 出力
  │     ├─ ba_tl/recognition/relock.py         数pxズレ・拡大率差への ROI 自動再ロック（時計・コスト独立）
  │     ├─ ba_tl/recognition/{timer,cost,auto,pause,glyphs,profile,reader,segments}.py
  │     └─ ba_tl/cache.py                      SHA256ベースの安全キャッシュ管理
  │
  ├─ 3. スキルカード追跡・確認素材抽出
  │     ├─ ba_tl/recognition/run_cards.py      全凸1パス走査でのカード追跡（run_card_tracking_multi）
  │     ├─ ba_tl/recognition/cards.py          赤「キャンセル」帯＋白文字テンプレート照合・カード特徴量
  │     ├─ ba_tl/recognition/card_tracker.py   カード選択開始/終了・入れ替わり状態遷移
  │     ├─ ba_tl/recognition/ex_candidates.py  EX候補 CSV/JSONL 出力
  │     ├─ ba_tl/recognition/student_cards.py  RGBカラー特徴＋過去フレーム探索によるギャラリー生成
  │     ├─ ba_tl/recognition/opening_skills.py 開始スキル5枠（初期3枚＋補充2枚）抽出
  │     ├─ ba_tl/recognition/boss_hp.py        各凸の開始/終了ボスHPバー確認シート生成
  │     ├─ ba_tl/recognition/groggy.py         ボスHPバー直下グロッキーゲージ監視・突入時刻検出
  │     └─ ba_tl/recognition/evidence.py       対象確認シート・監査コンタクトシート切り出し
  │
  └─ 4. TL 後処理・整形・自動検算（生CSVは変更しない出力層）
        ├─ ba_tl/tl_loaders.py                 各種JSON読込（ラベル・対象・開始スキル・HP・グロッキー・略称）
        ├─ ba_tl/tl_postprocess.py             小数コスト算出・分裂統合・AUTO/即・コスト急減救出・キャンセル除去
        ├─ ba_tl/export_tl.py                  Discord版 / 詳細版 TL フォーマット出力・CLI
        └─ ba_tl/audit_tl.py                   コスト収支・見逃し候補の自動検算レポート生成
```

## よくある修正ポイント早見表

| やりたい修正 | 編集するファイル |
| :--- | :--- |
| Discord の出力文面や書式を変えたい | `ba_tl/export_tl.py` |
| 生徒の略称を追加・変更したい | `database/students_short_names.json`（ロジックは `ba_tl/tl_loaders.py`） |
| 小数コスト計算・`即`判定・キャンセル除去・見逃し救出を調整したい | `ba_tl/tl_postprocess.py` |
| 新しい解像度やアスペクト比の調整をしたい | `ba_tl/recognition/viewport.py` |
| 録画枠ズレの自動再ロック範囲を変えたい | `ba_tl/recognition/relock.py` |
| グロッキー検出の閾値を調整したい | `ba_tl/recognition/groggy.py` |
| 一括解析の実行順や生成物を変えたい | `ba_tl/run_all.py` |
| 対話メニューの選択肢を増やしたい | `ba_tl/menu.py` |
