"""Classificazione del tipo di richiesta con simple-jev (https://github.com/featherless-ai/simple-jev).

simple-jev trasforma un modello aperto in un classificatore: invece di generare testo legge i logit del
prossimo token per le etichette ammesse e restituisce una distribuzione di probabilita'. Qui lo si usa con
una domanda `choice`: le etichette (con una descrizione ciascuna) sono i tipi di richiesta.

Il modulo e' volutamente leggero (solo libreria standard): lo importano anche il gateway e i test.
Le probabilita' non sono calibrate (lo dicono gli autori): `incerto` si basa su soglie da tarare sui dati.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

log = logging.getLogger(__name__)

MAX_ETICHETTE = 32            # il server ne accetta 255; per un router sono gia' tantissime
MAX_NOME, MAX_DESCRIZIONE, MAX_TESTO, MAX_ALLEGATI = 64, 300, 8000, 64

ISTRUZIONI = (
    "Classifica il tipo di richiesta dell'utente scegliendo la categoria piu' adatta fra quelle elencate. "
    "Considera sia il testo sia l'elenco degli allegati (di cui conosci solo tipo e formato, non il contenuto). "
    "Se la richiesta e' una normale domanda o conversazione che non chiede di lavorare su un allegato "
    "o su un contenuto da verificare, scegli la categoria della conversazione generica."
)


class ErroreClassificatore(RuntimeError):
    """Il server di classificazione non risponde o ha risposto in modo inatteso."""


def valida_etichette(etichette) -> dict:
    """{nome: descrizione | None}, con limiti: sono dati dell'utente che finiscono in un prompt."""
    if not isinstance(etichette, dict) or not 2 <= len(etichette) <= MAX_ETICHETTE:
        raise ValueError(f"labels: servono da 2 a {MAX_ETICHETTE} etichette (oggetto nome -> descrizione)")
    out = {}
    for nome, desc in etichette.items():
        if not isinstance(nome, str) or not nome.strip() or len(nome) > MAX_NOME:
            raise ValueError(f"labels: nome non valido: {nome!r}")
        if desc is not None and (not isinstance(desc, str) or len(desc) > MAX_DESCRIZIONE):
            raise ValueError(f"labels: descrizione non valida per '{nome}'")
        out[nome] = desc
    return out


def valida_richiesta(testo, allegati) -> tuple[str, list[str]]:
    testo = (testo or "").strip() if isinstance(testo, (str, type(None))) else None
    if testo is None:
        raise ValueError("text deve essere una stringa")
    if len(testo) > MAX_TESTO:
        raise ValueError(f"text oltre {MAX_TESTO} caratteri")
    allegati = allegati or []
    if not isinstance(allegati, list) or len(allegati) > MAX_ALLEGATI or not all(
            isinstance(a, str) and len(a) <= MAX_NOME for a in allegati):
        raise ValueError("attachments: elenco di stringhe tipo:formato (es. 'img:jpg')")
    if not testo and not allegati:
        raise ValueError("serve almeno un testo o un allegato")
    return testo, allegati


def costruisci_richiesta(testo: str, allegati: list[str], etichette: dict, modello: str,
                         istruzioni: str = ISTRUZIONI) -> dict:
    """Corpo di POST /v1/classifier: lo `state` e' il contesto (dato, non istruzione), la domanda e' `choice`."""
    return {"model": modello,
            "state": {"richiesta_utente": testo, "allegati": allegati or "nessuno"},
            "questions": {"tipo": {"type": "choice", "instructions": istruzioni, "criteria": etichette}}}


def analizza(risposta: dict, soglia_confidenza: float, soglia_margine: float) -> dict:
    """Dalla risposta di simple-jev al risultato del pool."""
    try:
        r = risposta["answers"]["tipo"]
        probs = {str(k): float(v) for k, v in r["probabilities"].items()}
        classe = r["choice"]
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise ErroreClassificatore(f"risposta inattesa: {str(risposta)[:200]}") from e
    ordinate = sorted(probs.values(), reverse=True)
    top, margine = ordinate[0], ordinate[0] - (ordinate[1] if len(ordinate) > 1 else 0.0)
    return {"classe": classe,
            "probabilita": {k: round(v, 4) for k, v in probs.items()},
            "confidenza": round(top, 4), "margine": round(margine, 4),
            "incerto": top < soglia_confidenza or margine < soglia_margine,
            "soglie": {"confidenza": soglia_confidenza, "margine": soglia_margine}}


class JevClient:
    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def classifica(self, corpo: dict) -> dict:
        req = urllib.request.Request(self.base_url + "/v1/classifier", json.dumps(corpo).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise ErroreClassificatore(f"simple-jev HTTP {e.code}: {e.read()[:300]!r}") from e
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ErroreClassificatore(f"simple-jev non raggiungibile: {e}") from e

    def pronto(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False


def porta_libera() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class JevProcess:
    """Il server simple-jev come processo figlio, sempre su 127.0.0.1 (non ha autenticazione)."""

    def __init__(self, cmd: list[str], port: int, env: dict | None = None):
        self.cmd, self.port, self.env = cmd, port, env
        self.proc: subprocess.Popen | None = None
        self.client = JevClient(f"http://127.0.0.1:{port}")

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, timeout_s: float = 600.0):
        log.info("avvio simple-jev: %s", " ".join(self.cmd))
        # nuova sessione: il server puo' avere figli, vanno terminati come gruppo
        self.proc = subprocess.Popen(self.cmd, start_new_session=True, env=self.env or os.environ.copy())
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self.alive:
                raise ErroreClassificatore(f"simple-jev terminato durante l'avvio (rc={self.proc.returncode})")
            if self.client.pronto():
                return
            time.sleep(1)
        self.stop()
        raise ErroreClassificatore(f"simple-jev non pronto entro {timeout_s:.0f}s")

    def stop(self, grace_s: float = 20.0):
        if self.proc is None or not self.alive:
            return
        pgid = os.getpgid(self.proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        try:
            self.proc.wait(grace_s)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)
            self.proc.wait()
