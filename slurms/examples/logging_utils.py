"""Utilitários de Logging (.out vs .err), Salvamento Atômico e Captura de Sinais SLURM.

Por que usar este módulo?
1. O `logging.basicConfig()` padrão do Python manda TUDO (inclusive INFO) para `stderr` (`.err`).
   Aqui, `DEBUG`/`INFO` vão estritamente para `stdout` (`.out`) e `WARNING`/`ERROR`/`CRITICAL`
   vão estritamente para `stderr` (`.err`). Se o `.err` ficar vazio, o job rodou 100% limpo!
2. `atomic_save()` grava primeiro num `.tmp` no mesmo diretório e faz `os.replace()` (operação
   atômica POSIX), garantindo que o checkpoint NUNCA fique corrompido se o SLURM matar o processo
   no meio da gravação.
3. `GracefulSlurmStopper` escuta `SIGUSR1` (enviado por `#SBATCH --signal=B:USR1@120`) e
   `SIGTERM` para avisar o loop de treino a salvar o checkpoint de emergência e encerrar limpo.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
from pathlib import Path
from typing import Callable, Optional


class _MaxLevelFilter(logging.Filter):
    """Permite apenas registros com nível <= max_level (usado no handler de stdout)."""

    def __init__(self, max_level: int):
        super().__init__()
        self.max_level = max_level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno <= self.max_level


def setup_slurm_logging(
    name: str = "slurm_job",
    level: int = logging.INFO,
    rank: int = 0,
    log_only_rank0: bool = True,
) -> logging.Logger:
    """Configura logger com separação estrita:
      - DEBUG / INFO             -> sys.stdout (arquivo .out do SLURM)
      - WARNING / ERROR / CRIT   -> sys.stderr (arquivo .err do SLURM)
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers.clear()

    if log_only_rank0 and rank != 0:
        # Em Multi-GPU DDP, evita que ranks secundários dupliquem INFO no .out,
        # mas ainda permite que WARNING/ERROR de qualquer rank apareçam no .err!
        err_handler = logging.StreamHandler(sys.stderr)
        err_handler.setLevel(logging.WARNING)
        err_handler.setFormatter(
            logging.Formatter(
                f"[%(asctime)s][JOB={os.environ.get('SLURM_JOB_ID', 'local')}][R{rank}][%(levelname)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(err_handler)
        return logger

    job_id = os.environ.get("SLURM_JOB_ID", "local")
    fmt = logging.Formatter(
        f"[%(asctime)s][JOB={job_id}][R{rank}][%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Handler 1: stdout (.out) -> somente DEBUG e INFO
    out_handler = logging.StreamHandler(sys.stdout)
    out_handler.setLevel(logging.DEBUG)
    out_handler.addFilter(_MaxLevelFilter(logging.INFO))
    out_handler.setFormatter(fmt)

    # Handler 2: stderr (.err) -> somente WARNING, ERROR, CRITICAL
    err_handler = logging.StreamHandler(sys.stderr)
    err_handler.setLevel(logging.WARNING)
    err_handler.setFormatter(fmt)

    logger.addHandler(out_handler)
    logger.addHandler(err_handler)
    return logger


def atomic_save(path: Path, write_fn: Callable[[Path], None]) -> None:
    """Grava arquivo de forma atômica via `<path>.tmp` + `os.replace`.

    Exemplo:
        atomic_save(Path("checkpoints/last.ckpt"), lambda tmp: torch.save(state, tmp))
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        write_fn(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class GracefulSlurmStopper:
    """Captura SIGUSR1 (timeout iminente do SLURM) e SIGTERM (cancelamento/preempção).

    No loop de treino, verifique `if stopper.should_stop:` no fim de cada batch ou época,
    salve o checkpoint atômico e saia com `sys.exit(0)`.
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.should_stop = False
        self.received_signal: Optional[str] = None
        self._logger = logger

        signal.signal(signal.SIGUSR1, self._handler)
        signal.signal(signal.SIGTERM, self._handler)

    def _handler(self, signum: int, _frame) -> None:
        sig_name = signal.Signals(signum).name
        self.should_stop = True
        self.received_signal = sig_name
        if self._logger is not None:
            # Vai para .err (WARNING) porque é um evento de interrupção do job
            self._logger.warning(
                "Sinal %s recebido do SLURM! Finalizando passo atual para salvar checkpoint seguro...",
                sig_name,
            )
