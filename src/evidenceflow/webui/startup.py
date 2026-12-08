"""一键启动时复用用户已有的本机 Milvus 管理脚本。"""

import socket
import subprocess
import time
from urllib.parse import urlsplit

from evidenceflow.config import Settings

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _port_open(host: str, port: int) -> bool:
    """只探测本机配置的监听端口，避免重复启动服务。"""
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def start_local_milvus(settings: Settings) -> None:
    """配置了本机启动脚本且端口尚未监听时，启动服务并等待它开始监听。"""
    script = settings.milvus_start_script
    if script is None:
        return
    endpoint = urlsplit(settings.milvus_uri)
    host, port = endpoint.hostname, endpoint.port or 19530
    if host not in _LOCAL_HOSTS or _port_open(host, port):
        return
    if not script.is_file():
        raise RuntimeError("找不到 MILVUS_START_SCRIPT 指定的启动脚本。")
    try:
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script.resolve()), "start"],
            check=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("本机 Milvus 启动失败，请检查 MILVUS_START_SCRIPT。") from exc
    until = time.monotonic() + 30
    while time.monotonic() < until:
        if _port_open(host, port):
            return
        time.sleep(0.5)
    raise RuntimeError("等待本机 Milvus 监听端口超时。")
