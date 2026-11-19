#!/usr/bin/env python3
"""aipool: CLI di debug per il Model Pool (solo libreria standard, nessuna dipendenza).

  aipool status                      servizi, worker, code, istanze MIG
  aipool logs [svc...] [-f] [-n N]   log uniti e leggibili (traceback compattati, ripetizioni raggruppate)
  aipool errors [svc...]             solo errori
  aipool task <id>                   stato/risultato di un task
  aipool test <modello> [file]       prova end-to-end con tempi (--demo-image: immagine generata)
  aipool restart <svc...|all>        riavvia servizi
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid as uuidlib
from datetime import datetime
from pathlib import Path

URL = os.environ.get("AIPOOL_URL", "http://127.0.0.1:8080")
ROOT = Path(__file__).resolve().parents[2]
# cli.py gira come script (non come pacchetto): la versione si legge da aipool/__init__.py
VERSION = re.search(r'__version__ = "([^"]+)"', (Path(__file__).parent / "__init__.py").read_text()).group(1)
SERVICES = {
    "gateway": "aipool-gateway",
    "llm-large": "aipool-llm-large",
    "llm-small": "aipool-llm-small",
    "vision": "aipool-vision",
    "external": "aipool-external",
    "mig": "aipool-mig",
}
TTY = sys.stdout.isatty()
RED, YEL, GRN, DIM, CYA = "31", "33", "32", "2", "36"
UNIT_COLORS = ["36", "35", "34", "32", "33", "96"]
ERR_RE = re.compile(r"ERROR|CRITICAL|Traceback|\u21b3|Exception|Error\b|OOM|out of memory|fallit|failed|terminato", re.I)


def c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if TTY else s


# ------------------------------------------------------------------ servizi
def resolve(names: list[str]) -> list[str]:
    if not names or "all" in names:
        return [u for k, u in SERVICES.items() if k != "mig"]
    out = []
    for n in names:
        if n in SERVICES:
            out.append(SERVICES[n])
        elif n.startswith("aipool-"):
            out.append(n)
        else:
            sys.exit(f"servizio sconosciuto '{n}'. Validi: {', '.join(SERVICES)}, all")
    return out


# --------------------------------------------------------------------- log
def journal_entries(units: list[str], since: str | None, n: int | None, follow: bool):
    cmd = ["journalctl", "--no-pager", "-o", "json"]
    for u in units:
        cmd += ["-u", u]
    if since:
        cmd += ["--since", since]
    if n:
        cmd += ["-n", str(n)]
    if follow:
        cmd.append("-f")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for line in p.stdout:  # type: ignore[union-attr]
            try:
                d = json.loads(line)
            except ValueError:
                continue
            msg = d.get("MESSAGE")
            if not isinstance(msg, str):
                continue
            ts = datetime.fromtimestamp(int(d["__REALTIME_TIMESTAMP"]) / 1e6).strftime("%m-%d %H:%M:%S")
            unit = d.get("UNIT") or d.get("_SYSTEMD_UNIT", "?")
            yield ts, re.sub(r"^aipool-|\.service$", "", unit), msg
    except KeyboardInterrupt:
        pass
    finally:
        p.terminate()
        err = p.stderr.read() if p.stderr else ""
        if err.strip() and ("ermission" in err or "not seeing" in err or "No journal" in err):
            print(c(YEL, "journalctl: permessi insufficienti. Usa sudo, oppure: "
                    "sudo usermod -aG systemd-journal $USER (poi rifai il login)"), file=sys.stderr)


def stdin_entries():
    """Modalita' --stdin: legge log incollati (formato journalctl 'short')."""
    rx = re.compile(r"^\w{3} +\d+ ([\d:]+) \S+ \S+?(?:\[\d+\])?: (.*)$")
    for line in sys.stdin:
        line = line.rstrip("\n")
        m = rx.match(line)
        yield (m.group(1), "-", m.group(2)) if m else ("", "-", line)


def collapse(entries):
    """Nasconde i frame dei traceback Python: resta una riga con l'eccezione finale."""
    state: dict[str, int] = {}
    for ts, unit, msg in entries:
        if msg.startswith("Traceback (most recent call last)"):
            state[unit] = 0
            continue
        if unit in state:
            if msg == "" or msg[0] in " \t":
                state[unit] += 1
                continue
            hidden = state.pop(unit)
            yield ts, unit, f"\u21b3 traceback ({hidden} righe nascoste): {msg}"
            continue
        yield ts, unit, msg


def render(entries, grep: re.Pattern | None):
    last: dict[str, list] = {}  # unit -> [msg, ripetizioni nascoste]
    colors: dict[str, str] = {}

    def flush(unit):
        rep = last.get(unit)
        if rep and rep[1]:
            print(c(DIM, f"{'':>20} \u21b3 ripetuto {rep[1]} volte"))

    try:
        for ts, unit, msg in entries:
            msg = re.sub(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ ", "", msg)  # timestamp python: c'e' gia' il nostro
            if grep and not grep.search(msg):
                continue
            rep = last.get(unit)
            if rep and rep[0] == msg:
                rep[1] += 1
                continue
            flush(unit)
            last[unit] = [msg, 0]
            col = colors.setdefault(unit, UNIT_COLORS[len(colors) % len(UNIT_COLORS)])
            lvl = RED if re.search(r"\bERROR\b|\bCRITICAL\b|\u21b3", msg[:80]) else YEL if re.search(r"\bWARNING\b", msg[:80]) else None
            print(f"{c(DIM, ts)} {c(col, unit[:11].ljust(11))} {c(lvl, msg) if lvl else msg}", flush=True)
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    for u in list(last):
        flush(u)


def cmd_logs(a, errors_only: bool = False):
    grep = re.compile(a.grep, re.I) if a.grep else (ERR_RE if errors_only else None)
    if a.stdin:
        stream = stdin_entries()
    else:
        n = a.lines if a.lines else (None if a.since else 100)
        stream = journal_entries(resolve(a.services), a.since, n, a.follow)
    render(stream if a.full else collapse(stream), grep)


# --------------------------------------------------------------------- HTTP
def http(method: str, path: str, body: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(URL + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, {}
    except (urllib.error.URLError, OSError) as e:
        return 0, {"error": f"gateway non raggiungibile ({URL}): {e}"}


def short(obj, limit: int = 1500) -> str:
    s = json.dumps(obj, indent=2, ensure_ascii=False)
    return s if len(s) <= limit else s[:limit] + f"\n... ({len(s) - limit} caratteri omessi)"


# ------------------------------------------------------------------- status
def cmd_status(_a):
    print(c("1", "Servizi"))
    for short_name, unit in SERVICES.items():
        try:
            st = subprocess.run(["systemctl", "is-active", unit], capture_output=True, text=True).stdout.strip() or "n/d"
        except FileNotFoundError:
            st = "n/d (systemctl assente)"
        print(f"  {short_name:<12} {c(GRN, st) if st == 'active' else c(RED, st)}")

    print(c("1", "\nGateway / worker"))
    code, data = http("GET", "/status")
    if code != 200:
        print("  " + c(RED, data.get("error", f"HTTP {code}")))
    else:
        for name, w in sorted(data["workers"].items()):
            age = time.time() - float(w.get("ts", 0))
            print(f"  {name:<16} caricato={w.get('loaded') or '-':<14} inflight={w.get('inflight', '-'):<3} "
                  f"vram_libera={w.get('free_gb') or w.get('free_gb', '-')} GB  (heartbeat {age:.0f}s fa)")
        if not data["workers"]:
            print("  " + c(YEL, "nessun worker attivo (heartbeat assente)"))
        print(c("1", "\nCode"))
        for q, ln in sorted(data["queues"].items()):
            print(f"  {q:<24} {c(YEL, str(ln)) if ln else '0'}")

    print(c("1", "\nIstanze MIG"))
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        print("  nvidia-smi non trovato")
        return
    present = set(re.findall(r"MIG-[0-9a-f-]+", out))
    envf = ROOT / ".env"
    if not envf.exists():
        print("  .env non trovato")
        return
    for line in envf.read_text().splitlines():
        if line.startswith("MIG_") and "=" in line:
            k, v = line.split("=", 1)
            ok = v.strip() in present
            print(f"  {k:<15} {v.strip()}  {c(GRN, 'ok') if ok else c(RED, 'MANCANTE: rilancia scripts/setup_mig.sh')}")


# ------------------------------------------------------------- task / test
def cmd_task(a):
    code, data = http("GET", f"/tasks/{a.task_id}")
    print(short(data) if code == 200 else c(RED, f"HTTP {code}: {data}"))


def post_json(path: str, obj: dict):
    return http("POST", path, json.dumps(obj).encode(), {"Content-Type": "application/json"})


def post_file(path: str, file: Path):
    b = uuidlib.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{file.name}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + file.read_bytes() + f"\r\n--{b}--\r\n".encode()
    return http("POST", path, body, {"Content-Type": f"multipart/form-data; boundary={b}"})


DEMO_LINES = ["Fattura n. 2026/0457", "Totale: 1.234,56 EUR", "Data: 16/10/2026"]  # come scripts/make_ocr_test_image.py


def make_demo_image() -> Path:
    """Genera un'immagine con testo noto usando il Pillow di uno dei venv del progetto."""
    out = Path("/tmp/aipool_ocr_test.png")
    for venv in ("llm", "vision", "gateway"):
        py = ROOT / "venv" / venv / "bin" / "python"
        if py.exists() and subprocess.run([str(py), str(ROOT / "scripts" / "make_ocr_test_image.py"), str(out)],
                                          capture_output=True).returncode == 0:
            return out
    sys.exit(c(RED, "impossibile generare l'immagine di prova: serve Pillow in venv/llm (o vision)"))


def cmd_test(a):
    t0 = time.time()
    img = Path(a.file) if a.file else (make_demo_image() if a.demo_image else None)
    if img is not None:
        # prima come modello vLLM multimodale (glm_ocr, smallvlm); se non lo e', come modello vision (yolo, ppocr)
        prompt = a.prompt or ("Text Recognition:" if "ocr" in a.model else "Descrivi l'immagine in una frase.")
        mime = "image/png" if img.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(img.read_bytes()).decode()
        body = {"max_tokens": 1024, "temperature": 0, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": prompt}]}]}
        code, data = post_json(f"/llm/{a.model}", body)
        if code == 404:
            code, data = post_file(f"/vision/{a.model}", img)
    else:
        code, data = post_json(f"/llm/{a.model}", {"messages": [{"role": "user", "content": a.prompt or "Rispondi solo: ok"}],
                                                    "max_tokens": 32})
        if code == 404:
            sys.exit(c(RED, f"'{a.model}' non e' un modello LLM: passa un'immagine (aipool test {a.model} foto.jpg) "
                            f"o usa --demo-image"))
    if code != 202:
        sys.exit(c(RED, f"invio fallito (HTTP {code}): {data}"))
    tid = data["task_id"]
    print(f"task {tid}" + (f"  (immagine: {img})" if img else ""))
    seen = None
    while time.time() - t0 < a.timeout:
        _, t = http("GET", f"/tasks/{tid}")
        st = t.get("status")
        if st != seen:
            print(f"  {time.time() - t0:6.1f}s  {st}")
            seen = st
        if st == "done":
            res = t["result"]
            text = res["choices"][0]["message"]["content"] if "choices" in res else short(res, 800)
            print(c(GRN, f"OK in {time.time() - t0:.1f}s:"), text)
            if a.demo_image and not a.file:
                print(c(DIM, "testo atteso: " + " | ".join(DEMO_LINES)))
            return
        if st == "failed":
            print(c(RED, f"FALLITO: {t.get('error')}"))
            print(c(DIM, f"debug: aipool logs -g {tid[:8]}   |   aipool errors"))
            sys.exit(1)
        time.sleep(1)
    sys.exit(c(YEL, f"timeout dopo {a.timeout}s (stato: {seen}). Vedi: aipool status"))


def cmd_restart(a):
    units = resolve(a.services)
    sys.exit(subprocess.call(["sudo", "systemctl", "restart", *units]))


def main():
    ap = argparse.ArgumentParser(prog="aipool", description="CLI di debug del Model Pool")
    ap.add_argument("--version", action="version", version=f"aipool {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_log_args(p):
        p.add_argument("services", nargs="*", help=f"{', '.join(SERVICES)} (default: tutti)")
        p.add_argument("-f", "--follow", action="store_true", help="segui in tempo reale")
        p.add_argument("-n", "--lines", type=int, help="ultime N righe (default 100)")
        p.add_argument("--since", help='es. "10 min ago", "today"')
        p.add_argument("-g", "--grep", help="filtra con regex (id task, modello, ...)")
        p.add_argument("--full", action="store_true", help="non compattare i traceback")
        p.add_argument("--stdin", action="store_true", help="leggi log incollati da stdin")

    p = sub.add_parser("logs", help="log dei servizi")
    add_log_args(p)
    p.set_defaults(fn=lambda a: cmd_logs(a))
    p = sub.add_parser("errors", help="solo errori")
    add_log_args(p)
    p.set_defaults(fn=lambda a: cmd_logs(a, errors_only=True))
    sub.add_parser("status", help="stato generale").set_defaults(fn=cmd_status)
    p = sub.add_parser("task", help="mostra un task")
    p.add_argument("task_id")
    p.set_defaults(fn=cmd_task)
    p = sub.add_parser("test", help="prova end-to-end")
    p.add_argument("model")
    p.add_argument("file", nargs="?", help="immagine (modelli vision, OCR e VLM)")
    p.add_argument("--demo-image", action="store_true", help="genera un'immagine di prova con testo noto")
    p.add_argument("--prompt", help="default: 'Rispondi solo: ok'; con immagine 'Text Recognition:' per i modelli OCR")
    p.add_argument("--timeout", type=int, default=600)
    p.set_defaults(fn=cmd_test)
    p = sub.add_parser("restart", help="riavvia servizi")
    p.add_argument("services", nargs="*")
    p.set_defaults(fn=cmd_restart)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
