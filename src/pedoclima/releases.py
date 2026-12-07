"""Publicação de arquivos em Releases do GitHub (via gh CLI)."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path


def publicar(arquivos: Sequence[Path], tag: str, titulo: str, notas: str) -> None:
    """Cria o release `tag` se não existir e envia os arquivos (substituindo os de mesmo nome)."""
    vista = subprocess.run(["gh", "release", "view", tag], check=False, capture_output=True)
    existe = vista.returncode == 0
    if not existe:
        subprocess.run(["gh", "release", "create", tag, "--target", "main", "--title", titulo,
                        "--notes", notas], check=True)
    else:
        subprocess.run(["gh", "release", "edit", tag, "--notes", notas], check=True)
    subprocess.run(["gh", "release", "upload", tag, "--clobber", *map(str, arquivos)], check=True)
