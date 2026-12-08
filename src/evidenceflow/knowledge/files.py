"""知识库状态文件的原子提交。"""

import os
import tempfile
import time
from pathlib import Path


def write_text_atomic(path: Path, text: str) -> None:
    """落盘后替换同目录的目标，每次读者只能看到完整的新旧版本之一。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(temp_name, path)
                return
            except PermissionError as error:
                # Windows 的短暂读取句柄会阻止替换，等读者关闭后重试同一份已落盘内容。
                if getattr(error, "winerror", None) not in {5, 32} or attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        Path(temp_name).unlink(missing_ok=True)
