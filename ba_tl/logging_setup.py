"""コンソールとUTF-8ファイルにログを保存。"""
import logging
from datetime import datetime
from pathlib import Path

def setup_logging(work_dir: Path) -> None:
    folder = work_dir / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".log"
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(folder / name, encoding="utf-8")],
        force=True,
    )
