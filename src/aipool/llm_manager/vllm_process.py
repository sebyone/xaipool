from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import time
from pathlib import Path

import httpx

from aipool.common.config import InstanceCfg, ModelCfg

log = logging.getLogger(__name__)


def build_cmd(mc: ModelCfg, inst: InstanceCfg, port: int) -> list[str]:
    v = mc.vllm
    util = v.gpu_memory_utilization or inst.vllm_gpu_memory_utilization
    lora = v.lora
    # Con LoRA il modello base e' il checkpoint di base e l'adapter e' esposto con il nome del modello.
    model_path = lora.base_path if lora else mc.path
    cmd = ["vllm", "serve", model_path,
           "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", f"{mc.name}-base" if lora else mc.name,
           "--gpu-memory-utilization", str(util),
           "--max-model-len", str(v.max_model_len),
           "--max-num-seqs", str(v.max_num_seqs),
           "--dtype", v.dtype]
    if v.quantization:
        cmd += ["--quantization", v.quantization]
    if v.enforce_eager:
        cmd.append("--enforce-eager")
    if lora:
        cmd += ["--enable-lora", "--lora-modules", f"{mc.name}={mc.path}", "--max-lora-rank", str(lora.max_rank)]
    return cmd + v.extra_args


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class VllmProcess:
    def __init__(self, mc: ModelCfg, inst: InstanceCfg, port: int | None = None):
        # porta libera scelta dal sistema: senza container tutti i vLLM condividono 127.0.0.1,
        # una porta fissa farebbe parlare un manager con il vLLM di un'altra istanza
        self.mc, self.inst, self.port = mc, inst, port or _free_port()
        self.proc: asyncio.subprocess.Process | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def start(self, timeout_s: float = 600.0):
        # transformers scambia un percorso inesistente per un repo HF, con un errore fuorviante: meglio fallire subito
        for p in [self.mc.path, *([self.mc.vllm.lora.base_path] if self.mc.vllm.lora else [])]:
            if not Path(p, "config.json").exists() and not Path(p, "adapter_config.json").exists():
                raise FileNotFoundError(f"modello non trovato in {p} (manca config.json / adapter_config.json)")
        cmd = build_cmd(self.mc, self.inst, self.port)
        log.info("avvio vLLM: %s", " ".join(cmd))
        # nuova sessione: vLLM spawna worker figli, vanno terminati come gruppo
        env = os.environ.copy()
        # sitecustomize che aggira il bug vLLM+MIG (vedi shims/sitecustomize.py); ereditato dai processi figli
        shims = str(Path(__file__).resolve().parents[1] / "shims")
        env["PYTHONPATH"] = shims + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self.proc = await asyncio.create_subprocess_exec(*cmd, start_new_session=True, env=env)
        deadline = time.monotonic() + timeout_s
        async with httpx.AsyncClient() as c:
            while time.monotonic() < deadline:
                if not self.alive:
                    raise RuntimeError(f"vLLM terminato durante l'avvio (rc={self.proc.returncode})")
                try:
                    if (await c.get(f"{self.base_url}/health", timeout=2)).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1)
        await self.stop()
        raise TimeoutError(f"vLLM non pronto entro {timeout_s:.0f}s")

    async def stop(self, grace_s: float = 30.0):
        if self.proc is None:
            return
        if self.alive:
            pgid = os.getpgid(self.proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            try:
                await asyncio.wait_for(self.proc.wait(), grace_s)
            except asyncio.TimeoutError:
                os.killpg(pgid, signal.SIGKILL)
                await self.proc.wait()
        self.proc = None
