"""Montagem da chamada e da lista de presentes, fora da API.

Mora aqui, e não no `api.py`, para ser usada por quem não é a API sem
duplicar a lógica: importar o `api.py` carrega o modelo de reconhecimento
(37 MB) e abre o banco no import, o que um script de linha de comando não pode
pagar a cada execução. Se a montagem existisse em dois lugares, o que
o painel mostra e o que outro sistema recebe divergiriam com o tempo.

Diferente de `core.chamada`, este módulo precisa do banco: ele LÊ o que a
chamada do dia é. `core.chamada` só opera sobre o JSON já montado.

O código veio do `api.py` como movimentação pura. A única adaptação: período
inválido levanta `PeriodoInvalido` em vez de `HTTPException`, porque o core não
depende do FastAPI — a API converte de volta em 400, com a mesma mensagem.
"""

import time

from . import chamada


class PeriodoInvalido(ValueError):
    """Dia ou horário mal formado. A API responde 400 com esta mensagem."""


_ISO = "%Y-%m-%dT%H:%M:%S%z"


def iso(ts: float) -> str:
    return time.strftime(_ISO, time.localtime(ts))


# Campos de detecção de uma linha — os que uma versão congelada empresta
# quando os dados brutos do dia já foram apagados.
_CAMPOS_DETECCAO = ("primeira_vez", "ultima_vez", "passagens", "melhor_score",
                    "fontes")


class Presenca:
    """A chamada do dia, lida do banco.

    `snap_base` e `tracks_base` são as pastas de imagens já resolvidas — é
    contra elas que se confere se a foto de uma versão congelada ainda existe.
    `escola_id` é o do config, carimbado na lista de presentes.
    """

    def __init__(self, db, snap_base, tracks_base, escola_id: str = ""):
        self.db = db
        self.snap_base = snap_base
        self.tracks_base = tracks_base
        self.escola_id = escola_id

    @classmethod
    def do_config(cls, cfg, db) -> "Presenca":
        """A mesma montagem que a API usa, a partir do config.

        Pastas e escola lidas do mesmo jeito que a API lê — é o que garante
        que o envio à gestão e a rota `/attendance/presentes` produzam a mesma
        lista.
        """
        from .config import project_path
        snap = project_path(cfg.storage.snapshots_dir).resolve()
        tracks = project_path(
            (cfg.get("tracking") or {}).get("crops_dir", "data/tracks")).resolve()
        escola = str((cfg.get("escola") or {}).get("id") or "").strip()
        return cls(db, snap, tracks, escola)

    def janela(self, dia: str, inicio: str, fim: str):
        """Converte dia + horas em uma janela de timestamps no fuso LOCAL do Pi.

        O fuso importa: o consumidor precisa saber a que 'dia' os dados se
        referem, e comparar horário local com UTC produziria chamada de outro
        dia perto da meia-noite. Devolvemos também os limites em ISO para o
        outro sistema poder conferir o que foi consultado.
        """
        if dia:
            try:
                d = time.strptime(dia, "%Y-%m-%d")
            except ValueError:
                raise PeriodoInvalido("Parâmetro 'dia' inválido. Use AAAA-MM-DD.")
            base = (d.tm_year, d.tm_mon, d.tm_mday)
        else:
            agora = time.localtime()
            base = (agora.tm_year, agora.tm_mon, agora.tm_mday)

        def hora(texto, padrao):
            if not texto:
                return padrao
            try:
                h, _, m = texto.partition(":")
                h, m = int(h), int(m or 0)
                if not (0 <= h <= 23 and 0 <= m <= 59):
                    raise ValueError
                return h, m
            except ValueError:
                raise PeriodoInvalido(f"Horário inválido: {texto!r}. Use HH:MM.")

        h0, m0 = hora(inicio, (0, 0))
        h1, m1 = hora(fim, (23, 59))
        t0 = time.mktime((*base, h0, m0, 0, 0, 0, -1))
        t1 = time.mktime((*base, h1, m1, 59, 0, 0, -1))
        if t1 <= t0:
            raise PeriodoInvalido("'fim' precisa ser depois de 'inicio'.")
        return t0, t1

    def _foto_existe(self, url: str) -> bool:
        for prefixo, base in (("/snapshots/", self.snap_base),
                              ("/tracks/", self.tracks_base)):
            if url.startswith(prefixo):
                alvo = (base / url[len(prefixo):]).resolve()
                return alvo.is_relative_to(base) and alvo.is_file()
        return False

    def completar_aluno_id(self, p: dict) -> None:
        """COMPATIBILIDADE com payload congelado ANTES da troca matricula -> aluno_id.

        Não é sobra: não remova enquanto puder existir versão congelada daquela
        época. Essas versões têm `matricula` em cada linha e `sem_matricula` no
        topo, sem `aluno_id` nem `sem_aluno_id`. Servidas como estão, a lista de
        presentes iria para a integração com `aluno_id: null` em todo mundo — e
        `sem_aluno_id` acusando a turma inteira de cadastro incompleto.

        O ID é completado AO SERVIR, a partir do cadastro atual (pelo
        `person_id`), e o payload guardado não é reescrito. A versão congelada é
        o registro de quem esteve presente; o identificador não é fato de
        presença, é o vínculo com o outro sistema — o mesmo raciocínio de tirar
        `foto_url` de foto que a retenção apagou. E é o ID de HOJE que casa com a
        gestão: a matrícula antiga gravada na linha não casaria.

        Linha sem `person_id` (anonimizada) continua sem ID. Alterações valem só
        para esta resposta: `p` vem de `json.loads` a cada consulta.
        """
        antigas = [l for l in chamada.linhas(p) if "aluno_id" not in l]
        if not antigas and "sem_matricula" not in p:
            return                               # versão já no formato atual
        ids = {pessoa["id"]: pessoa.get("aluno_id")
               for pessoa in self.db.list_people(incluir_removidos=True)}
        for l in antigas:
            pid = l.get("person_id")
            l["aluno_id"] = ids.get(pid) if pid is not None else None
            # A chave velha sai da RESPOSTA. Ficando, quem consome receberia dois
            # identificadores — e o `recontar` (que olha `aluno_id` OU
            # `matricula`) contaria como cadastrado quem hoje está sem ID.
            l.pop("matricula", None)
        # `recontar` cria `sem_aluno_id`, mas não apaga o `sem_matricula` que o
        # payload antigo já trazia: sem o pop, as duas chaves sairiam juntas.
        p.pop("sem_matricula", None)
        chamada.recontar(p)

    def servir_versao(self, v: dict, vigente: int | None) -> dict:
        """A chamada congelada, com os dados do fechamento aplicados por cima.

        O payload foi gravado no instante ANTERIOR ao fechamento, então diz
        `conferida: false` e traz o aviso de chamada aberta. Quem fechou, quando
        e qual versão vêm da linha da versão.

        `vigente` é a versão que o fechamento atual representa (None se o dia
        está reaberto). Servir outra é servir histórico, e a resposta diz isso.
        """
        p = v["payload"]
        for l in chamada.linhas(p):
            # A retenção apaga as fotos bem antes do registro (7 dias nas
            # trilhas, 30 nas passagens). Link para foto que não existe mais só
            # produziria imagem quebrada na tela e 404 no sistema que consome.
            if l.get("foto_url") and not self._foto_existe(l["foto_url"]):
                l.pop("foto_url", None)
                l.pop("foto_score", None)
        self.completar_aluno_id(p)
        eh_vigente = vigente is not None and v["versao"] == vigente
        p.update({
            "conferida": True,
            "congelada": True,
            "versao": v["versao"],
            "versao_vigente": eh_vigente,
            "ultima_versao": self.db.ultima_versao(p["periodo"]["dia"]),
            "fechamento": {"em": iso(v["closed_at"]), "autor": v["autor"] or None,
                           "versao": v["versao"]},
            "aviso": None if eh_vigente else (
                f"Versão {v['versao']}, guardada como histórico: a chamada deste "
                "dia foi reaberta ou fechada de novo depois dela, e esta não é "
                "a versão vigente."),
        })
        return p

    def montar_chamada(self, dia: str = "", inicio: str = "", fim: str = "",
                       ao_vivo: bool = False) -> dict:
        """Monta a chamada: a resposta de `/attendance`.

        Também é o que o fechamento congela e de onde sai a lista de presentes.

        Dia fechado devolve a versão CONGELADA, não um recálculo — é o que
        impede reprocessamento, exclusão ou retenção de mudarem em silêncio uma
        chamada já conferida. `ao_vivo=True` força o recálculo (é o que o
        fechamento usa para gerar a versão). Janela parcial (`inicio`/`fim`)
        também recalcula: a versão congelada é do dia inteiro.
        """
        db = self.db
        t0, t1 = self.janela(dia, inicio, fim)
        dia_iso = time.strftime("%Y-%m-%d", time.localtime(t0))
        dia_inteiro = not inicio and not fim
        fechamento = db.attendance_closure(dia_iso)

        if fechamento and fechamento.get("versao") and dia_inteiro and not ao_vivo:
            v = db.attendance_version(dia_iso, fechamento["versao"])
            if v is not None:
                return self.servir_versao(v, vigente=fechamento["versao"])

        automatico = {l["person_id"]: l for l in db.attendance(t0, t1)}
        # Foto da melhor detecção de cada pessoa, para a conferência humana
        # poder olhar o rosto antes de confirmar.
        fotos = db.melhores_fotos(t0, t1)
        correcoes = db.attendance_overrides(dia_iso)
        # Quem estava matriculado NESTE dia: os ativos e os removidos depois do
        # início dele. Aluno removido do cadastro continua nas chamadas antigas
        # (presente ou ausente) e some das seguintes.
        todos = [p for p in db.list_people(incluir_removidos=True)
                 if p["removido_em"] is None or p["removido_em"] > t0]
        # Só as pendências DESTE período. As do banco inteiro faziam qualquer
        # dia parecer incompleto enquanto houvesse alguém passando hoje.
        pendentes = db.count_pending_tracks(t0, t1)

        # Dia reaberto cujos dados brutos a retenção já apagou: sem isto,
        # reabrir partiria do zero e mostraria todo mundo ausente. O que o
        # sistema viu naquele dia só existe na última versão congelada, então
        # ela vira a base do automático. As correções (que não são apagadas)
        # seguem valendo.
        base = None
        if dia_inteiro and not automatico and not db.tem_registros_brutos(t0, t1):
            base = db.attendance_version(dia_iso)
        vistos_na_base = ({l["person_id"]: l for l in chamada.linhas(base["payload"])
                           if l.get("detectado_pelo_sistema")} if base else {})

        presentes, ausentes = [], []

        for p in todos:
            pid = p["id"]
            auto = automatico.get(pid)
            da_base = vistos_na_base.get(pid)
            corr = correcoes.get(pid)
            detectado = auto is not None or da_base is not None
            # A correção manual, quando existe, prevalece sobre o automático.
            presente = bool(corr["presente"]) if corr else detectado

            if corr and corr["presente"] and not detectado:
                origem = chamada.MANUAL_PRESENTE    # falso negativo do reconhecimento
            elif corr and not corr["presente"] and detectado:
                origem = chamada.MANUAL_AUSENTE     # falso positivo do reconhecimento
            elif detectado:
                origem = "automatico"
            else:
                origem = "nao_identificado"

            linha = {"person_id": pid, "aluno_id": p.get("aluno_id"),
                     "nome": p["name"], "origem": origem,
                     "detectado_pelo_sistema": detectado,
                     # Saiu do cadastro depois deste dia: fica na chamada, sem
                     # foto (as imagens dele foram apagadas).
                     "removido": p["removido_em"] is not None}
            if corr:
                linha["correcao"] = {"motivo": corr["motivo"] or None,
                                     "autor": corr["autor"] or None,
                                     "em": iso(corr["created_at"])}
            if auto:
                linha.update({
                    "primeira_vez": iso(auto["primeira"]),
                    "ultima_vez": iso(auto["ultima"]),
                    "passagens": auto["passagens"],
                    "melhor_score": round(auto["melhor_score"], 3),
                    "fontes": (auto["fontes"] or "").split(","),
                })
                # As duas origens guardam imagem em bases diferentes, então a
                # URL precisa sair daqui pronta — quem consome não deveria ter
                # que saber dessa separação interna.
                foto = fotos.get(pid)
                if foto and foto["foto"]:
                    url_base = "/snapshots/" if foto["fonte"] == "realtime" else "/tracks/"
                    linha["foto_url"] = f"{url_base}{foto['foto']}"
                    linha["foto_score"] = round(foto["score"], 3)
            elif da_base:
                # Sem foto: ela foi apagada junto com os dados brutos.
                linha.update({k: da_base[k] for k in _CAMPOS_DETECCAO if k in da_base})
            (presentes if presente else ausentes).append(linha)

        presentes.sort(key=lambda x: (x.get("primeira_vez") or "~", x["nome"]))
        ausentes.sort(key=lambda x: x["nome"].lower())

        resposta = {
            "periodo": {
                "dia": dia_iso,
                "inicio": iso(t0),
                "fim": iso(t1),
                "fuso": time.strftime("%Z", time.localtime(t0)),
            },
            "completo": pendentes == 0,
            "trilhas_pendentes": pendentes,
            # `conferida` é mais forte que `completo`: significa que uma PESSOA
            # revisou e fechou. Quem for gravar falta deveria exigir isto.
            "conferida": fechamento is not None,
            "fechamento": ({"em": iso(fechamento["closed_at"]),
                            "autor": fechamento["autor"] or None,
                            "versao": fechamento.get("versao")}
                           if fechamento else None),
            # Recalculada agora, não congelada. `ultima_versao` diz se este dia
            # já foi fechado antes (e foi reaberto); `base`, se o automático
            # veio de uma versão congelada porque os dados brutos já foram
            # apagados.
            "congelada": False,
            "versao": None,
            "ultima_versao": db.ultima_versao(dia_iso),
            "base": ({"versao": base["versao"],
                      "motivo": "os registros brutos deste dia já foram apagados "
                                "pela retenção; o que o sistema detectou vem da "
                                "última versão fechada"}
                     if base else None),
            # Os totais abaixo são preenchidos por `chamada.recontar`, a partir
            # das listas — a mesma regra usada ao tirar alguém de uma versão.
            "total_cadastrados": 0,
            "total_presentes": 0,
            # Quem está sem ID não pode ser casado pelo sistema da escola.
            # Exposto aqui para o problema aparecer antes de virar falta errada.
            "sem_aluno_id": 0,
            # `marcados_presentes` e `marcados_ausentes` medem o acerto do
            # reconhecimento no dia: o primeiro conta quem o sistema deixou
            # passar; o segundo, quem ele identificou errado.
            "correcoes": {},
            "presentes": presentes,
            "ausentes": ausentes,
            "aviso": (None if fechamento else
                      "Chamada NÃO conferida. Quem não foi identificado pode ter "
                      "passado sem ser detectado — revise antes de registrar falta."),
        }
        return chamada.recontar(resposta)

    def lista_presentes(self, dia: str = "") -> dict:
        """A resposta de `/attendance/presentes`: só quem está presente.

        Ver a docstring da rota para o significado de cada campo.
        """
        c = self.montar_chamada(dia)
        # Contado ANTES da projeção abaixo, que descarta `person_id` e
        # `removido` — sem eles não dá para separar o cadastro incompleto
        # (corrigível) do aluno anonimizado ou removido (que não tem como
        # ganhar ID). Mesma regra do `recontar`: esta lista vai para outro
        # sistema, e um "falta ID" que ninguém pode resolver vira a cozinha
        # procurando problema inexistente.
        sem_id = sum(1 for l in c["presentes"] if chamada.falta_aluno_id(l))
        # Ordem alfabética: a de `/attendance` é por horário de entrada, que
        # aqui não interessa e dificultaria conferir a lista contra a sala.
        presentes = sorted(({"aluno_id": l.get("aluno_id"), "nome": l["nome"]}
                            for l in c["presentes"]),
                           key=lambda p: p["nome"].lower())
        return {
            "escola_id": self.escola_id or None,
            "dia": c["periodo"]["dia"],
            "total": len(presentes),
            "presentes": presentes,
            "meta": {
                "conferida": c["conferida"],
                "completo": c["completo"],
                "sem_aluno_id": sem_id,
            },
        }
