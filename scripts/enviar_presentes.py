"""Envia a lista de presentes ao sistema de gestão da escola (contagem da merenda).

Roda pelo timer `facial-envio.timer` a cada 5 minutos. Cada rodada:

  1. a partir do `integracao.horario`, monta a lista de hoje — pelo MESMO
     caminho da rota `/attendance/presentes` — e a dos dias recentes que já
     tiveram envio (pega fechamento e correção feitos depois);
  2. se o conteúdo mudou desde a última entrega daquele dia, enfileira a
     entrega seguinte; se não mudou, não faz nada;
  3. drena a fila: tenta o que está pendente, com espera crescente entre as
     tentativas.

Sem `integracao.url`, `token`, `auth_header` ou `escola.id`, só registra que a
integração não está configurada e sai com sucesso. Sem `horario`, o
agendamento não roda. Assim o timer pode ficar ligado antes de o outro lado
mandar os dados.

Uso:
    python scripts/enviar_presentes.py                         # o que o timer roda
    python scripts/enviar_presentes.py --dia 2026-11-23        # reenvio manual de um dia
    python scripts/enviar_presentes.py --dry-run               # monta e mostra, sem enviar nem gravar
    python scripts/enviar_presentes.py --reenviar-recusadas    # depois de corrigir a causa

O `--dry-run` imprime o payload, que tem nome de criança: é para rodar à mão,
no terminal. As execuções normais nunca imprimem payload nem token.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import envio  # noqa: E402
from core.config import load_config_or_exit  # noqa: E402
from core.database import Database  # noqa: E402


def _dia(texto: str) -> str:
    try:
        time.strptime(texto, "%Y-%m-%d")
    except ValueError:
        raise argparse.ArgumentTypeError("use AAAA-MM-DD")
    return texto


def main(argv=None, transporte=None, agora: float = None, log=None) -> int:
    """`transporte`, `agora` e `log` existem para os testes: sem rede, com
    relógio controlado e com a saída capturada."""
    ap = argparse.ArgumentParser(
        description="Envia a lista de presentes ao sistema de gestão.")
    ap.add_argument("--dia", type=_dia,
                    help="verifica e envia este dia (AAAA-MM-DD), ignorando o horário")
    ap.add_argument("--dry-run", action="store_true",
                    help="monta e mostra o payload, sem enviar nem gravar nada")
    ap.add_argument("--reenviar-recusadas", action="store_true",
                    help="devolve à fila as entregas recusadas (depois de corrigir a causa)")
    args = ap.parse_args(argv)

    cfg = load_config_or_exit()
    db = Database(cfg.storage.db_path)
    imprimir = log or (lambda texto: print(texto, flush=True))
    return envio.executar(
        cfg, db,
        transporte=transporte or envio.transporte_http,
        agora=agora, dia=args.dia, dry_run=args.dry_run,
        reenviar_recusadas=args.reenviar_recusadas, log=imprimir,
        # No terminal, cada aviso aparece sempre. Pelo timer (sem terminal),
        # só quando a situação muda — senão o journal ganha a mesma linha a
        # cada 5 minutos e ninguém mais lê.
        repetir_avisos=bool(log) or sys.stdout.isatty())


if __name__ == "__main__":
    raise SystemExit(main())
