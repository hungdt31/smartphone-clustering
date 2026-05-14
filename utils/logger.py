# utils/logger.py

from datetime import datetime


class PipelineLogger:
    """Logger đơn giản cho pipeline — in có màu và timestamp."""

    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    CYAN   = "\033[96m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"

    def section(self, title: str):
        bar = "=" * 55
        ts  = datetime.now().strftime("%H:%M:%S")
        print(f"\n{self.BOLD}{self.CYAN}{bar}")
        print(f"  [{ts}] {title}")
        print(f"{bar}{self.RESET}")

    def info(self, msg: str):
        print(f"{self.GREEN}  ✔ {msg}{self.RESET}")

    def warn(self, msg: str):
        print(f"{self.YELLOW}  ⚠ {msg}{self.RESET}")

    def error(self, msg: str):
        print(f"{self.RED}  ✘ {msg}{self.RESET}")

    def kv(self, key: str, value):
        print(f"    {key:<28}: {value}")
