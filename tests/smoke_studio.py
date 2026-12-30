"""Check an installed copy the way a new user would use it, from install to training files.

Run it outside the repository, with the Python that llm-data-lab is installed in:

    python path/to/tests/smoke_studio.py

It starts ``llm-data-lab studio``, uploads logs, reads the results, counts tokens, downloads the
training files and stops the studio. It needs no network and is not collected by pytest.
"""

import http.cookiejar
import io
import json
import os
import platform
import re
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.request
import zipfile
from importlib import resources
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers

WINDOWS = os.name == "nt"
COMMAND = str(Path(sysconfig.get_path("scripts")) / ("llm-data-lab" + ".exe" * WINDOWS))
RECORDS = 6000  # Large enough that several processes share the work.


def many_runs() -> bytes:
    lines = []
    for i in range(RECORDS):
        messages = [
            {"role": "user", "content": f"Task {i // 2}: what is the weather in town {i // 2}?"},
            {"role": "assistant", "content": f"Answer {i}. " + "It is sunny. " * 60},
        ]
        lines.append(json.dumps({"messages": messages, "success": i % 2 == 0}))
    return "\n".join(lines).encode()


class Studio:
    def __init__(self, work: Path) -> None:
        flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {}
        self.process = subprocess.Popen(
            [COMMAND, "studio", "--no-browser", "--work-dir", str(work), "--workers", "2"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=work.parent, **flags,
        )
        output = []
        for line in self.process.stdout:
            output.append(line)
            found = re.search(r"(http://127\.0\.0\.1:\d+)/\?token=\S+", line)
            if found:
                break
        else:
            raise SystemExit("The studio did not start:\n" + "".join(output))
        self.base, self.address = found[1], found[0]
        cookies = urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
        self.opener = urllib.request.build_opener(cookies)

    def sign_in(self) -> None:
        self.page = self.opener.open(self.address, timeout=30).read().decode()

    def ask(self, method: str, path: str, body: bytes | dict | None = None) -> bytes:
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        request = urllib.request.Request(
            self.base + path, data=body, method=method, headers={"X-Studio": "1"}
        )
        with self.opener.open(request, timeout=60) as reply:
            return reply.read()

    def json(self, *args: object) -> dict:
        return json.loads(self.ask(*args))

    def wait(self, path: str, *stages: str) -> dict:
        for _ in range(1200):
            status = self.json("GET", path)
            if status["stage"] in stages:
                return status
            assert status["stage"] != "failed", status
            time.sleep(0.1)
        raise AssertionError(status)

    def check(self, name: str, data: bytes) -> str:
        run = self.json("POST", f"/api/runs?name={name}", data)["id"]
        self.wait(f"/api/runs/{run}", "ready")
        self.json("POST", f"/api/runs/{run}/start", {"label_field": "success"})
        status = self.wait(f"/api/runs/{run}", "done", "ready")
        assert status["stage"] == "done", status
        return run

    def stop(self) -> None:
        self.process.send_signal(signal.CTRL_BREAK_EVENT if WINDOWS else signal.SIGINT)
        self.process.wait(60)


def rows(content: bytes) -> int:
    return pq.read_table(io.BytesIO(content)).num_rows


def main() -> None:
    package = resources.files("llm_data_lab")
    assert "site-packages" in str(package), f"This is not an installed copy: {package}"
    example = (package / "studio" / "example.jsonl").read_bytes()
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder) / "work"
        work.mkdir()
        studio, second = Studio(work), Studio(work)
        try:
            assert studio.base != second.base, "Two studios share one port."
            second.sign_in()
            studio.sign_in()
            for name in re.findall(r'(?:src|href)="(/?static/[^"]+)"', studio.page):
                assert studio.ask("GET", "/" + name.lstrip("/")), name
            for font in re.findall(rb'url\("?(fonts/[^")]+)', studio.ask("GET", "/static/style.css")):
                assert studio.ask("GET", "/static/" + font.decode())[:4] == b"wOF2", font

            run = studio.check("example.jsonl", example)
            overview = studio.json("GET", f"/api/runs/{run}/overview")
            assert overview["records"] == 17 and overview["outcomes"]["sft"] == 7, overview
            assert studio.json("GET", f"/api/runs/{run}/records/1")["steps"]
            assert studio.json("GET", f"/api/runs/{run}/pairs")["pairs"]

            tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            name = studio.json("POST", "/api/tokenizers", tokenizer.to_str().encode())["name"]
            studio.json("POST", f"/api/runs/{run}/tokens", {"tokenizer": name})
            counted = studio.wait(f"/api/runs/{run}/tokens", "done")["result"]
            assert counted["conversations"] == 7 and counted["tokens"] > 0

            archive = zipfile.ZipFile(io.BytesIO(studio.ask("GET", f"/api/runs/{run}/archive")))
            exported = {n: rows(archive.read(n)) for n in archive.namelist() if "sft_trl." in n}
            assert sum(exported.values()) == 7, exported

            started = time.monotonic()
            large = studio.check("many.jsonl", many_runs())
            seconds = time.monotonic() - started
            overview = studio.json("GET", f"/api/runs/{large}/overview")
            assert overview["records"] == RECORDS and overview["pairs"] == RECORDS // 2, overview
            studio.ask("DELETE", f"/api/runs/{run}")
        finally:
            second.stop()
            studio.stop()
        left = [str(p.relative_to(work)) for p in work.rglob("*")]
        assert not left, f"The studio left files behind: {left[:5]}"

        (Path(folder) / "logs.jsonl").write_bytes(example)
        subprocess.run(
            [COMMAND, "prepare", "logs.jsonl", "-o", "training_data", "--label-field", "success"],
            cwd=folder, check=True, stdout=subprocess.DEVNULL,
        )
        written = (Path(folder) / "training_data").glob("sft_trl.*.parquet")
        assert sum(pq.read_table(path).num_rows for path in written) == 7
    print(f"OK: {platform.platform()}, Python {platform.python_version()}. {RECORDS:,} records "
          f"checked in {seconds:.1f} s.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
