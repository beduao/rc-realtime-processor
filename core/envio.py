"""Envio da lista de presentes ao sistema de gestão da escola (push, com fila).

O Pi faz POST no sistema de gestão — a contagem da merenda. O combinado, que define as regras daqui:

  - a chave é `escola_id` + `dia`: cada envio SUBSTITUI a lista inteira do
    dia, não acumula;
  - `entrega` só sobe dentro desse par, e entrega menor que a já processada é
    descartada por eles.

Por isso: qualquer mudança no conteúdo gera entrega nova (trilha processada,
correção manual, fechamento). Não se espera a chamada fechar — o objetivo do
projeto é que a conferência humana deixe de ser necessária, então `conferida`
pode nunca virar true, e a merenda não pode ficar esperando.

Nada aqui fala com a rede diretamente: o transporte é recebido por parâmetro,
para os testes rodarem sem internet. O padrão é `transporte_http`.

O que nunca vai para o log nem para o banco como erro: o token e o payload
(tem nome de criança). O `--dry-run` mostra o payload porque é um comando
manual, rodado por quem quer vê-lo.
"""

import hashlib
import json
import socket
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta

from .presenca import Presenca, iso

# --------------------------------------------------------------------------- #
# O que fazer com cada resposta — o ÚNICO lugar que decide isso.
#
# É o ponto que pode mudar quando o outro lado confirmar o formato da resposta
# de sucesso. Se "sucesso" passar a depender do corpo (ex.: 200 com
# {"ok": false}), é aqui que muda, e só aqui.
# --------------------------------------------------------------------------- #
ENVIADA, REENVIAR, RECUSADA = "enviada", "reenviar", "recusada"

# 4xx que podem se resolver sozinhos ou com correção de config, sem mudar o
# payload: credencial (401/403, o caso mais provável enquanto a integração é
# configurada), tempo esgotado do lado deles (408) e limite de taxa (429).
REENVIAVEIS_4XX = frozenset({401, 403, 408, 429})


def classificar_resposta(status: int) -> str:
    """`enviada` (2xx), `reenviar` (pode melhorar sozinho) ou `recusada`.

    Recusada é o que reenviar NUNCA conserta: 400, 404, 409, 422 — payload ou
    URL errados. Tentar de novo a cada hora para sempre, com o erro só no log,
    é exatamente a falha invisível que a fila existe para evitar; recusada
    fica parada e aparece na tela até alguém agir. Código fora das duas listas
    (3xx, outros 4xx) cai aqui pelo mesmo motivo: não há razão para supor que
    vá se resolver sozinho. Os 3xx só chegam aqui porque `transporte_http`
    não segue redirecionamento — ver `_SemRedirecionar`.
    """
    if 200 <= status < 300:
        return ENVIADA
    if status in REENVIAVEIS_4XX or 500 <= status < 600:
        return REENVIAR
    return RECUSADA


# Espera entre tentativas: 1, 2, 4, 8, 16, 32 e no máximo 60 minutos. Sem
# limite de tentativas: a linha só sai da fila enviada, recusada ou
# substituída — nunca some por desistência.
ESPERA_MAXIMA_MINUTOS = 60


def espera_minutos(tentativas: int) -> int:
    return min(ESPERA_MAXIMA_MINUTOS, 2 ** max(0, tentativas - 1))


# Dias anteriores revisitados a cada execução, para pegar fechamento ou
# correção feitos depois do dia. Só os que já tiveram entrega: dia passado que
# nunca foi enviado só sai com `--dia`.
JANELA_CORRECAO_DIAS = 7

# Pendente há mais que isto vira aviso na tela.
ALERTA_PENDENTE_HORAS = 24


# --------------------------------------------------------------------------- #
# Configuração
# --------------------------------------------------------------------------- #
class ConfigIntegracao:
    """O bloco `integracao:` do config, mais o `escola.id`."""

    def __init__(self, cfg):
        bloco = cfg.get("integracao") or {}

        def texto(chave):
            return str(bloco.get(chave) or "").strip()

        self.url = texto("url")
        self.auth_header = texto("auth_header")
        # O prefixo NÃO leva strip: o espaço de "Bearer " faz parte dele.
        self.auth_prefixo = str(bloco.get("auth_prefixo") or "")
        self.token = texto("token")
        self.horario = texto("horario")
        try:
            self.timeout = float(bloco.get("timeout_segundos") or 10)
        except (TypeError, ValueError):
            self.timeout = 10.0
        self.escola_id = str((cfg.get("escola") or {}).get("id") or "").strip()

    def faltando(self) -> list[str]:
        """O que falta para poder enviar. Lista vazia = configurada."""
        falta = [nome for nome, valor in (
            ("integracao.url", self.url), ("integracao.token", self.token),
            ("integracao.auth_header", self.auth_header),
            # Sem escola, o outro lado recebe lista sem dono: a chave dele é
            # escola_id + dia, e com várias escolas não daria para separar.
            ("escola.id", self.escola_id)) if not valor]
        return falta

    def hora_minuto(self):
        """(h, m) do horário de envio, ou None se vazio ou mal formado."""
        try:
            h, m = (int(x) for x in self.horario.split(":"))
        except ValueError:
            return None
        return (h, m) if 0 <= h <= 23 and 0 <= m <= 59 else None

    def cabecalhos(self) -> dict:
        return {"Content-Type": "application/json; charset=utf-8",
                self.auth_header: f"{self.auth_prefixo}{self.token}"}


# --------------------------------------------------------------------------- #
# Conteúdo, assinatura e payload
# --------------------------------------------------------------------------- #
def assinatura(lista: dict) -> str:
    """Resumo do CONTEÚDO da lista — sem `entrega` nem `gerado_em`.

    Esses dois mudam a cada envio e fariam toda lista parecer nova. Os
    presentes entram ordenados por (nome, aluno_id): a ordem não pode, sozinha,
    gerar entrega.
    """
    canonico = {
        "escola_id": lista.get("escola_id"),
        "dia": lista["dia"],
        "total": lista["total"],
        "presentes": sorted(lista["presentes"],
                            key=lambda p: (p["nome"].lower(), p.get("aluno_id") or "")),
        "meta": lista["meta"],
    }
    texto = json.dumps(canonico, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":"))
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def gerado_em(agora: float) -> str:
    """Horário local com offset no formato combinado: `-03:00`, com dois-pontos.

    Não é o `iso()` da API, que gera `-0300` — formato que nem todo parser
    aceita e que não é o do contrato.
    """
    return datetime.fromtimestamp(agora).astimezone().isoformat(timespec="seconds")


def montar_payload(lista: dict, entrega: int, agora: float) -> dict:
    """O corpo do POST, na ordem do contrato."""
    return {
        "escola_id": lista.get("escola_id"),
        "dia": lista["dia"],
        "entrega": entrega,
        "gerado_em": gerado_em(agora),
        "total": lista["total"],
        "presentes": lista["presentes"],
        "meta": lista["meta"],
    }


# --------------------------------------------------------------------------- #
# Transporte
# --------------------------------------------------------------------------- #
class _SemRedirecionar(urllib.request.HTTPRedirectHandler):
    """Não segue redirecionamento: o 3xx volta como código e vira `recusada`.

    O padrão do urllib, diante de 301/302/303 em resposta a um POST, refaz o
    pedido como GET, SEM o corpo, levando o cabeçalho com o token para o
    endereço novo — mesmo que seja outro servidor. Se esse GET devolver 200, a
    entrega era marcada `enviada` sem a lista ter chegado: a falha silenciosa
    que a fila existe para evitar. O caso provável é a URL configurada com
    http:// e o servidor deles mandando para https://. Recusada, a entrega
    aparece na tela com "HTTP 301", e o conserto é corrigir a URL no config.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None     # None = não redirecionar; o urllib levanta HTTPError


_ABRIDOR = urllib.request.build_opener(_SemRedirecionar)


def transporte_http(url: str, cabecalhos: dict, corpo: bytes,
                    timeout: float) -> int:
    """POST de verdade. Devolve o status HTTP; falha de rede levanta exceção.

    O corpo da resposta não é lido: não é preciso para decidir, e poderia ecoar
    nome de criança para dentro do log.
    """
    req = urllib.request.Request(url, data=corpo, headers=cabecalhos,
                                 method="POST")
    try:
        with _ABRIDOR.open(req, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        exc.close()
        return int(exc.code)


def descrever_falha(exc: BaseException) -> str:
    """Erro de rede em texto seguro: sem URL (que poderia levar token na query)."""
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(exc, urllib.error.URLError):
        motivo = exc.reason
        if isinstance(motivo, (socket.timeout, TimeoutError)):
            return "timeout"
        detalhe = getattr(motivo, "strerror", None)
        return f"rede: {type(motivo).__name__}" + (f" ({detalhe})" if detalhe else "")
    return type(exc).__name__


# --------------------------------------------------------------------------- #
# Fila
# --------------------------------------------------------------------------- #
def _dia_vazio(db, presenca: Presenca, dia: str) -> bool:
    """Nenhuma passagem e nenhuma correção: provavelmente não houve aula."""
    t0, t1 = presenca.janela(dia, "", "")
    return not db.tem_registros_brutos(t0, t1) and not db.attendance_overrides(dia)


def atualizar_dia(db, presenca: Presenca, dia: str, agora: float, log,
                  dry_run: bool = False) -> str:
    """Monta a lista do dia e enfileira entrega nova se o conteúdo mudou.

    Devolve "igual", "pulado", "enfileirada" ou, no dry-run, "mudou".
    """
    lista = presenca.lista_presentes(dia)
    ass = assinatura(lista)
    ultima = db.ultima_entrega(dia)
    if ultima and ultima["assinatura"] == ass:
        return "igual"                      # silencioso: roda a cada 5 minutos

    if ultima is None and _dia_vazio(db, presenca, dia):
        # Mandar 0 faria a cozinha preparar para ninguém; não mandar é notado,
        # e a consulta de reconciliação cobre. Mas silêncio sozinho
        # significaria tanto "não teve aula" quanto "o Pi está fora do ar" —
        # por isso o pulo fica registrado e aparece no /health.
        motivo = "nenhuma passagem nem correção registrada no dia"
        anterior = db.estado_integracao("dia_pulado")
        if not anterior or anterior.get("dia") != dia:
            log(f"[envio] {dia}: dia pulado, não enviado ({motivo})")
        if not dry_run:
            db.salvar_estado_integracao("dia_pulado",
                                        {"dia": dia, "motivo": motivo}, agora)
        return "pulado"

    if dry_run:
        proxima = (ultima["entrega"] + 1) if ultima else 1
        log(f"[dry-run] {dia}: o conteúdo mudou; seria a entrega {proxima}, "
            f"com {lista['total']} presente(s). Payload:")
        log(json.dumps(montar_payload(lista, proxima, agora),
                       ensure_ascii=False, indent=2))
        return "mudou"

    n = db.enfileirar_entrega(dia, lista.get("escola_id"),
                              lambda num: montar_payload(lista, num, agora),
                              ass, agora)
    # O dia foi pulado no horário, mas depois alguém passou (ou foi corrigido):
    # não foi dia sem aula. Deixar o registro faria o /health afirmar o
    # contrário do que foi enviado.
    pulado = db.estado_integracao("dia_pulado")
    if pulado and pulado.get("dia") == dia:
        db.apagar_estado_integracao("dia_pulado")
    meta = lista["meta"]
    log(f"[envio] {dia}: entrega {n} na fila ({lista['total']} presente(s), "
        f"completo={meta['completo']}, conferida={meta['conferida']})")
    return "enfileirada"


def drenar(db, conf: ConfigIntegracao, transporte, agora: float, log,
           dia: str = None) -> dict:
    """Tenta mandar o que está na fila e já pode ser tentado."""
    contagem = {ENVIADA: 0, REENVIAR: 0, RECUSADA: 0}
    for e in db.entregas_prontas(agora, dia):
        corpo = json.dumps(e["payload"], ensure_ascii=False).encode("utf-8")
        rotulo = f"{e['dia']} entrega {e['entrega']}"
        try:
            status = transporte(conf.url, conf.cabecalhos(), corpo, conf.timeout)
        except Exception as exc:                          # noqa: BLE001
            destino, erro = REENVIAR, descrever_falha(exc)
        else:
            destino = classificar_resposta(status)
            erro = None if destino == ENVIADA else f"HTTP {status}"

        if destino == ENVIADA:
            db.registrar_tentativa(e["dia"], e["entrega"], "enviada", agora)
            log(f"[envio] {rotulo}: enviada (HTTP {status}), "
                f"{e['payload'].get('total')} presente(s)")
        elif destino == REENVIAR:
            espera = espera_minutos(e["tentativas"] + 1)
            db.registrar_tentativa(e["dia"], e["entrega"], "pendente", agora,
                                   erro, agora + espera * 60)
            log(f"[envio] {rotulo}: falhou ({erro}); nova tentativa em "
                f"{espera} min")
        else:
            db.registrar_tentativa(e["dia"], e["entrega"], "recusada", agora, erro)
            log(f"[envio] {rotulo}: RECUSADA ({erro}) — não será reenviada. "
                "Corrija a causa e rode com --reenviar-recusadas")
        contagem[destino] += 1
    return contagem


def _hoje(agora: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(agora))


def dias_a_verificar(db, conf: ConfigIntegracao, agora: float) -> list[str]:
    """Hoje, a partir do horário; e os dias recentes que já tiveram envio."""
    hoje = _hoje(agora)
    desde = (datetime.fromtimestamp(agora).date()
             - timedelta(days=JANELA_CORRECAO_DIAS)).isoformat()
    dias = db.dias_com_entrega(desde, hoje)
    h, m = conf.hora_minuto()
    local = time.localtime(agora)
    if (local.tm_hour, local.tm_min) >= (h, m):
        dias.append(hoje)
    return dias


def executar(cfg, db, transporte=transporte_http, agora: float = None,
             dia: str = None, dry_run: bool = False,
             reenviar_recusadas: bool = False, log=print,
             repetir_avisos: bool = True) -> int:
    """Uma rodada completa: verificar dias, enfileirar o que mudou e drenar.

    Sempre devolve 0. Falha de envio vai para a coluna do banco e para o log,
    nunca derruba o processo: o timer roda de novo em 5 minutos.

    `repetir_avisos=False` (o timer) só registra "não configurada" e "sem
    horário" quando a situação muda. Uma linha igual a cada 5 minutos é o tipo
    de log que treina a gente a ignorar o log.
    """
    agora = time.time() if agora is None else agora
    conf = ConfigIntegracao(cfg)
    anterior = db.estado_integracao("ultima_execucao") or {}

    def registrar(situacao: str, **extra):
        if not dry_run:
            db.salvar_estado_integracao(
                "ultima_execucao", {"em": agora, "situacao": situacao, **extra},
                agora)

    def avisar(situacao: str, texto: str):
        if repetir_avisos or anterior.get("situacao") != situacao:
            log(texto)

    falta = conf.faltando()
    presenca = Presenca.do_config(cfg, db)

    if dry_run:
        # O dry-run serve justamente para ver o payload ANTES de o outro lado
        # responder: monta mesmo sem config, sem horário e fora do horário.
        if falta:
            log(f"[dry-run] integração não configurada (falta: {', '.join(falta)}); "
                "montando mesmo assim, sem enviar")
        for d in [dia or _hoje(agora)]:
            atualizar_dia(db, presenca, d, agora, log, dry_run=True)
        prontas = db.entregas_prontas(agora, dia)
        log(f"[dry-run] {len(prontas)} entrega(s) na fila seriam tentadas agora. "
            "Nada foi gravado nem enviado.")
        return 0

    if falta:
        avisar("nao_configurada",
               f"[envio] integração com a gestão não configurada (falta: "
               f"{', '.join(falta)}) — nada enviado, nada na fila")
        registrar("nao_configurada", faltando=falta)
        return 0

    if not dia and conf.hora_minuto() is None:
        avisar("sem_horario",
               "[envio] integracao.horario vazio ou inválido (use HH:MM) — "
               "agendamento parado, nada enviado")
        registrar("sem_horario")
        return 0

    try:
        if reenviar_recusadas:
            n = db.reenfileirar_recusadas(agora)
            log(f"[envio] {n} entrega(s) recusada(s) de volta à fila")
        dias = [dia] if dia else dias_a_verificar(db, conf, agora)
        for d in dias:
            try:
                atualizar_dia(db, presenca, d, agora, log)
            except Exception as exc:                      # noqa: BLE001
                log(f"[envio] {d}: não consegui montar a lista "
                    f"({type(exc).__name__}: {exc})")
        drenar(db, conf, transporte, agora, log, dia)
        resumo = db.resumo_entregas()
        registrar("ok", pendentes=resumo["pendentes"],
                  recusadas=resumo["recusadas"])
    except Exception as exc:                              # noqa: BLE001
        log(f"[envio] erro inesperado: {type(exc).__name__}: {exc}")
        try:
            registrar("erro", erro=type(exc).__name__)
        except Exception:                                 # noqa: BLE001
            pass
    return 0


# --------------------------------------------------------------------------- #
# Para o /health e o painel
# --------------------------------------------------------------------------- #
def resumo(db, agora: float = None) -> dict:
    """Situação da integração, só com números — nenhum nome de criança.

    Fila parada sem limite de tentativas e com erro só no log é uma falha que
    dura semanas sem ninguém ver. Isto vai para a tela.
    """
    agora = time.time() if agora is None else agora
    r = db.resumo_entregas()
    execucao = db.estado_integracao("ultima_execucao")
    horas = (round((agora - r["pendente_mais_antiga"]) / 3600, 1)
             if r["pendente_mais_antiga"] else None)
    return {
        # "ok", "nao_configurada", "sem_horario", "erro" — ou None se o envio
        # nunca rodou (timer desligado ou instalação antiga).
        "situacao": execucao.get("situacao") if execucao else None,
        "ultima_execucao": iso(execucao["em"]) if execucao else None,
        "pendentes": r["pendentes"],
        "pendente_mais_antiga_horas": horas,
        "recusadas": r["recusadas"],
        "ultimo_erro": r["ultimo_erro"],
        # O motivo de cada situação, em separado: recusa (ex.: HTTP 404) e
        # pendência (ex.: timeout) pedem ações diferentes.
        "erro_recusada": r["erro_recusada"],
        "erro_pendente": r["erro_pendente"],
        "ultimo_envio_ok": iso(r["ultimo_envio_ok"]) if r["ultimo_envio_ok"] else None,
        # Distingue "não teve aula" de "o Pi está fora do ar": dia pulado por
        # não ter ninguém fica registrado; Pi parado não registra nada. Sai
        # daqui se o mesmo dia ganhar entrega depois (ver `atualizar_dia`).
        "dia_pulado": db.estado_integracao("dia_pulado"),
        "alerta": bool(r["recusadas"]) or (horas is not None
                                           and horas > ALERTA_PENDENTE_HORAS),
    }
