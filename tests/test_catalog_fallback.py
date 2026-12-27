"""Gaiaが混雑しているとき、非同期の窓口に切り替わることの確認（通信はしない）。

使い方: python tests/test_catalog_fallback.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from catalog import _run_query  # noqa: E402


class Job:
    def __init__(self, value):
        self.value = value

    def get_results(self):
        return self.value


class FakeGaia:
    def __init__(self, error=None):
        self.error, self.calls = error, []

    def launch_job(self, query):
        self.calls.append("sync")
        if self.error:
            raise self.error
        return Job("同期の結果")

    def launch_job_async(self, query):
        self.calls.append("async")
        return Job("非同期の結果")


g = FakeGaia()
assert _run_query(g, "q", False) == ("同期の結果", False) and g.calls == ["sync"]
g = FakeGaia(OSError("Error 503:\nServer overloaded"))
assert _run_query(g, "q", False) == ("非同期の結果", True) and g.calls == ["sync", "async"]
g = FakeGaia()
assert _run_query(g, "q", True) == ("非同期の結果", True) and g.calls == ["async"]
g = FakeGaia(ConnectionError("ネットにつながらない"))
try:
    _run_query(g, "q", False)
except ConnectionError:
    assert g.calls == ["sync"]
else:
    raise AssertionError("混雑以外のエラーは、そのまま知らせること")
print("すべて合格")
