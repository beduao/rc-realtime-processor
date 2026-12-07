"""Suíte de regressão do projeto — roda sem câmera e sem os modelos ONNX.

Uso:
    python tests/test_all.py            # tudo (~90s: alguns testes sobem o
                                        #  worker de verdade e esperam)
    python tests/test_all.py tracker    # só os testes cujo nome contém "tracker"
    python tests/test_all.py modo       # os de troca de modo

Não usa pytest de propósito: assim roda no Pi sem instalar nada além do que o
worker já precisa. Os testes que exigem os modelos ou a câmera real são pulados
com aviso, em vez de falhar.

Cobre principalmente as partes onde um erro seria SILENCIOSO: alinhamento dos
recortes, contagem de frames, votação, escrita atômica e retenção.
"""

import json
import os
import shutil
import sys
import tempfile
import threading
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

TESTES = []
TMP = None


def teste(fn):
    TESTES.append(fn)
    return fn


# --------------------------------------------------------------------------- #
# apoio
# --------------------------------------------------------------------------- #
def face_em(x, y, s=100):
    """Linha do YuNet (15 valores) para um rosto na posição dada."""
    f = np.zeros(15, np.float32)
    f[:4] = [x, y, s, s]
    f[4:14] = [x + .30 * s, y + .32 * s, x + .70 * s, y + .32 * s,
               x + .50 * s, y + .52 * s, x + .35 * s, y + .75 * s,
               x + .65 * s, y + .75 * s]
    f[14] = 0.99
    return f


def video_sintetico(caminho, frames=60, tam=(640, 480)):
    vw = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"MJPG"), 15, tam)
    for i in range(frames):
        img = np.full((tam[1], tam[0], 3), 30, np.uint8)
        cv2.circle(img, (60 + i * 8, tam[1] // 2), 55, (200, 200, 200), -1)
        vw.write(img)
    vw.release()


def escrever_config(**over):
    cfg = yaml.safe_load(open(os.path.join(RAIZ, "config.pi.example.yaml"),
                                    encoding="utf-8"))
    cfg["storage"]["db_path"] = os.path.join(TMP, "t.db")
    cfg["storage"]["snapshots_dir"] = os.path.join(TMP, "snaps")
    cfg["storage"]["live_path"] = os.path.join(TMP, "live.jpg")
    cfg["tracking"]["crops_dir"] = os.path.join(TMP, "tracks")
    for k, v in over.items():
        secao, _, chave = k.partition(".")
        cfg[secao][chave] = v
    caminho = os.path.join(TMP, "config.yaml")
    yaml.safe_dump(cfg, open(caminho, "w", encoding="utf-8"),
                   allow_unicode=True)
    os.environ["FACIAL_CONFIG"] = caminho
    import core.config as cc
    cc._cache = None
    return cfg


class EngineFalsa:
    """Substitui a FaceEngine: detecta um rosto que atravessa a cena."""
    cosine_threshold = 0.5

    def __init__(self, cfg=None, embed_proibido=False):
        self.n = 0
        self.embed_proibido = embed_proibido

    def detect(self, img):
        self.n += 1
        pos = self.n % 20
        return [face_em(40 + pos * 22, 190)] if pos < 12 else []

    def embed(self, img, face):
        if self.embed_proibido:
            raise AssertionError("este modo não deveria chamar embed()")
        v = np.ones(128, np.float32)
        v[0] = 2.0
        return v / np.linalg.norm(v)

    def match(self, vec, matriz, ids):
        if matriz is None or not len(ids):
            return None, 0.0
        s = matriz @ vec
        i = int(np.argmax(s))
        return ids[i], float(s[i])

    @staticmethod
    def best_face(faces):
        return max(faces, key=lambda f: float(f[2]) * float(f[3])) if faces else None


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@teste
def config_live_path_absoluto_e_fallback():
    from core.config import live_image_path, load_config
    escrever_config()
    cfg = load_config()
    assert str(live_image_path(cfg)) == os.path.join(TMP, "live.jpg")
    sem_storage = {k: v for k, v in cfg.items() if k != "storage"}
    assert live_image_path(sem_storage).name == "live.jpg"
    return "caminho absoluto respeitado; ausência de storage cai no padrão"


# --------------------------------------------------------------------------- #
# camera
# --------------------------------------------------------------------------- #
@teste
def camera_escolhe_backend_por_tipo_de_fonte():
    from core.camera import _backend_local, _parse_source, Camera
    # O backend de webcam por ÍNDICE depende da plataforma (V4L2 no Linux,
    # DirectShow no Windows), então vem de _backend_local() em vez de estar
    # fixo aqui. Fixar V4L2 fazia este teste falhar no Windows com um
    # "(0, 700)" enigmático — 700 é o CAP_DSHOW.
    local = _backend_local()
    casos = [("rtsp://a@1.2.3.4/x", cv2.CAP_FFMPEG, False),
             ("/tmp/v.avi", cv2.CAP_FFMPEG, False),
             (0, local, True), ("0", local, True),
             ("/dev/video0", cv2.CAP_V4L2, True)]
    for fonte, backend, e_local in casos:
        _, be = _parse_source(fonte)
        assert be == backend, (fonte, be, backend)
        assert Camera(fonte).is_local_device == e_local, fonte
    return f"{len(casos)} fontes classificadas corretamente"


@teste
def camera_read_new_nao_repete_nem_copia_a_esmo():
    from core.camera import Camera
    v = os.path.join(TMP, "v1.avi")
    video_sintetico(v, frames=40)
    cam = Camera(v, 0.2).start()
    try:
        assert cam.read_wait(timeout=10) is not None, "nenhum frame lido"
        seq, novos, vazios = 0, 0, 0
        fim = time.time() + 2
        while time.time() < fim:
            f, seq = cam.read_new(seq)
            novos += f is not None
            vazios += f is None
            time.sleep(0.002)
        assert novos > 0 and vazios > novos, (novos, vazios)
        return f"{novos} frames novos, {vazios} chamadas sem novidade evitaram cópia"
    finally:
        cam.stop()


# --------------------------------------------------------------------------- #
# tracker
# --------------------------------------------------------------------------- #
@teste
def tracker_iou_e_nitidez():
    from core.tracker import iou, sharpness
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [50, 50, 10, 10]) == 0.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 10, 10]) - 5 / 15) < 1e-6
    nitido = np.zeros((80, 80), np.uint8)
    nitido[::4] = 255
    borrado = cv2.GaussianBlur(nitido, (9, 9), 5)
    assert sharpness(nitido) > sharpness(borrado) * 3
    return "IoU correto; nitidez separa nítido de borrado"


@teste
def tracker_alinhamento_do_recorte_equivale_ao_frame_inteiro():
    """A garantia mais importante do modo captura.

    Se o alinhamento a partir do recorte divergir do alinhamento a partir do
    frame, os embeddings da fase 2 seriam diferentes dos do modo em tempo real
    e o limiar calibrado não valeria — uma falha silenciosa.
    """
    from core.tracker import crop_with_landmarks
    GABARITO = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)

    def alinhar(img, face):
        pts = np.asarray(face[4:14], np.float32).reshape(5, 2)
        M, _ = cv2.estimateAffinePartial2D(pts, GABARITO, method=cv2.LMEDS)
        return cv2.warpAffine(img, M, (112, 112), flags=cv2.INTER_LINEAR)

    frame = np.random.RandomState(7).randint(0, 255, (480, 640, 3), dtype=np.uint8)
    for rotulo, x, y in [("centro", 260, 180), ("borda esquerda", 6, 180),
                         ("topo", 260, 5), ("canto inferior", 520, 360)]:
        face = face_em(x, y)
        rec, local = crop_with_landmarks(frame, face, margin=0.4)
        dif = np.abs(alinhar(frame, face).astype(int) - alinhar(rec, local).astype(int)).mean()
        assert dif < 1.0, (rotulo, dif)

    # margem pequena DEVE degradar — confirma que 0.4 não é número mágico
    face = face_em(260, 180)
    rec, local = crop_with_landmarks(frame, face, margin=0.05)
    pior = np.abs(alinhar(frame, face).astype(int) - alinhar(rec, local).astype(int)).mean()
    assert pior > 5, pior
    return "idêntico ao pixel nas 4 posições; margem 0.05 degrada (diferença "
    f"{pior:.1f}), confirmando a necessidade da margem"


@teste
def tracker_agrupa_pessoas_e_descarta_deteccao_solitaria():
    from core.tracker import FaceTracker
    tr = FaceTracker(iou_threshold=0.3, max_missing_frames=3,
                     crops_per_track=3, min_track_frames=2)
    img = np.random.RandomState(1).randint(0, 255, (480, 640, 3), dtype=np.uint8)
    for i in range(12):
        faces = [face_em(20 + i * 25, 150)]
        if i >= 4:
            faces.append(face_em(500 - (i - 4) * 20, 200))
        assert tr.update(faces, img, i, now=100 + i * 0.1) == []
    assert len(tr.ativos) == 2, tr.ativos
    encerradas = []
    for i in range(12, 18):
        encerradas += tr.update([], img, i, now=102 + i * 0.1)
    assert len(encerradas) == 2, len(encerradas)
    assert all(t.frames >= 2 and t.crops for t in encerradas)

    solo = FaceTracker(max_missing_frames=1, min_track_frames=2)
    solo.update([face_em(10, 10)], img, 0, now=1.0)
    assert solo.update([], img, 5, now=2.0) == [] and solo.descartadas == 1
    return "2 pessoas viraram 2 trilhas; detecção de 1 frame descartada"


@teste
def tracker_guarda_os_recortes_mais_nitidos():
    from core.tracker import FaceTracker
    tr = FaceTracker(max_missing_frames=1, crops_per_track=2, min_track_frames=1)
    for i in range(6):
        img = np.zeros((480, 640, 3), np.uint8)
        padrao = np.zeros((300, 300, 3), np.uint8)
        padrao[::3] = 255
        if i != 3:                       # só o frame 3 é nítido
            padrao = cv2.GaussianBlur(padrao, (15, 15), 8)
        img[100:400, 100:400] = padrao
        tr.update([face_em(150, 150)], img, i, now=i * 0.1)
    crops = tr.flush()[0].crops
    q = [c[0] for c in crops]
    assert q == sorted(q, reverse=True) and q[0] > q[-1] * 100, q
    return f"ordenados por qualidade; melhor {q[0]:.0f} vs pior {q[-1]:.1f}"


# --------------------------------------------------------------------------- #
# banco
# --------------------------------------------------------------------------- #
@teste
def banco_trilhas_presenca_e_retencao():
    escrever_config()
    from core.database import Database
    db = Database(os.path.join(TMP, "b.db"))
    ana, bruno = db.add_person("Ana"), db.add_person("Bruno")
    db.add_person("Carla")                      # não aparece

    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    crop = [{"path": "x.jpg", "quality": 1.0, "face": "[]"}]
    for pid, nome, h in [(ana, "Ana", 7.5), (ana, "Ana", 7.6), (bruno, "Bruno", 7.8)]:
        tid = db.add_track(meia + h * 3600, meia + h * 3600 + 1, 9, crop)
        db.resolve_track(tid, pid, nome, 0.8, "[]")
    db.add_track(meia + 8 * 3600, meia + 8 * 3600 + 1, 5, crop)   # pendente

    pres = db.attendance(meia, meia + 86400)
    assert len(pres) == 2, pres
    ana_linha = next(p for p in pres if p["person_id"] == ana)
    assert ana_linha["passagens"] == 2, ana_linha
    assert db.count_tracks_by_status() == {"processado": 3, "pendente": 1}
    assert db.reset_processed_tracks() == 3
    assert db.count_tracks_by_status().get("pendente") == 4

    # retenção de eventos
    db.add_event(ana, "Ana", 0.9, "a.jpg", 1)
    antigo = time.time() - 90 * 86400
    with db._connect() as con:                  # noqa: SLF001
        con.execute("INSERT INTO events(person_id,name,score,ts,snapshot_path,is_known)"
                    " VALUES(?,?,?,?,?,?)", (ana, "Ana", 0.9, antigo, "b.jpg", 1))
    assert db.count_events() == 2
    assert db.purge_events_before(time.time() - 30 * 86400) == 1
    assert db.count_events() == 1
    return "presença agrupa por pessoa (Ana: 2 passagens, 1 linha); retenção e VACUUM ok"


# --------------------------------------------------------------------------- #
# votação (fase 2)
# --------------------------------------------------------------------------- #
@teste
def votacao_um_recorte_ruim_e_voto_vencido():
    from pathlib import Path
    from scripts.recognize_batch import processar_trilha

    class Galeria:
        ids = [7, 9]
        names = {7: "Ana", 9: "Bruno"}
        matrix = None

    def engine(votos):
        seq = list(votos)

        class E:
            def embed(s, img, face):
                return np.zeros(128, np.float32)

            def match(s, v, m, ids):
                return seq.pop(0)
        return E()

    # recortes reais em disco para o imread funcionar
    base = Path(TMP) / "vot"
    base.mkdir(parents=True, exist_ok=True)
    crops = []
    for i in range(3):
        nome = f"c{i}.jpg"
        cv2.imwrite(str(base / nome), np.full((80, 80, 3), 120, np.uint8))
        crops.append({"path": nome, "quality": 1.0, "face": json.dumps([0.0] * 15)})

    casos = [
        ([(7, .80), (9, .55), (7, .76)], 7, "Ana", "2 votos Ana vencem 1 Bruno"),
        ([(9, .52), (7, .88), (7, .85)], 7, "Ana", "recorte ruim isolado não decide"),
        ([(7, .80), (9, .79), (None, .10)], None, "Desconhecido", "sem maioria"),
        ([(7, .31), (7, .28), (9, .37)], None, "Desconhecido", "todos sob o limiar"),
    ]
    for votos, pid_esp, nome_esp, rotulo in casos:
        pid, nome, score, _, status = processar_trilha(
            engine(votos), Galeria(), base, {"id": 1}, crops, 0.5, 2)
        assert pid == pid_esp and nome == nome_esp, (rotulo, pid, nome)
        assert status == "processado"
    # média dos vencedores, não o máximo
    pid, _, score, _, _ = processar_trilha(
        engine([(7, .80), (9, .55), (7, .76)]), Galeria(), base, {"id": 1}, crops, 0.5, 2)
    assert abs(score - 0.78) < 1e-6, score
    return f"{len(casos)} cenários de votação corretos; score = média dos vencedores"


# --------------------------------------------------------------------------- #
# worker — os dois modos
# --------------------------------------------------------------------------- #
def _rodar_worker(segundos=8, **over):
    """Roda o worker em thread e o PARA antes de devolver.

    Deixar a thread viva contaminava os testes seguintes: o worker antigo
    continuava publicando no arquivo de status, e o teste seguinte lia o estado
    do worker errado.
    """
    import importlib
    import core.face_engine as fe
    v = os.path.join(TMP, "w.avi")
    if not os.path.exists(v):
        video_sintetico(v, frames=80)
    escrever_config(**{**over, "camera.rtsp_url": v,
                       "camera.reconnect_delay_seconds": 0.2})
    proibir = over.get("worker.mode") == "captura"
    fe.FaceEngine = lambda cfg: EngineFalsa(cfg, embed_proibido=proibir)
    w = importlib.import_module("worker")
    importlib.reload(w)
    w.STATS_EVERY_SECONDS = 3.0
    w.LIVE_WRITE_SECONDS = 0.2
    w.PARAR.clear()
    # argv=[] explícito: sem isso o argparse do worker leria o filtro passado
    # para a suíte (ex.: `python tests/test_all.py modo`) e abortaria.
    th = threading.Thread(target=lambda: w.main([]), daemon=True)
    th.start()
    try:
        time.sleep(segundos)
    finally:
        w.PARAR.set()
        th.join(timeout=15)
        w.PARAR.clear()


@teste
def worker_modo_realtime_gera_eventos_e_preview_atomico():
    from core.database import Database
    escrever_config()
    db = Database(os.path.join(TMP, "t.db"))
    pid = db.add_person("Maria")
    db.add_embedding(pid, EngineFalsa().embed(None, None))
    _rodar_worker(8, **{"worker.mode": "realtime", "worker.min_interval_seconds": 0.05,
                        "worker.process_every_n_frames": 1,
                        "worker.event_cooldown_seconds": 0.3})
    ev = db.list_events(limit=100)
    assert ev, "nenhum evento gerado"
    assert all(e["name"] == "Maria" and e["is_known"] == 1 for e in ev)
    snap = os.path.join(TMP, "snaps", ev[0]["snapshot_path"])
    assert cv2.imread(snap) is not None, snap
    live = os.path.join(TMP, "live.jpg")
    assert cv2.imread(live) is not None, "preview ilegível (escrita não atômica?)"
    assert not os.path.exists(live + ".part"), "sobrou arquivo temporário"
    ts = sorted(e["ts"] for e in ev)
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    assert all(g >= 0.29 for g in gaps), gaps
    return f"{len(ev)} eventos, cooldown respeitado, preview legível e sem .part"


@teste
def worker_modo_captura_rastreia_sem_reconhecer():
    from core.database import Database
    escrever_config()
    _rodar_worker(9, **{"worker.mode": "captura", "worker.draw_annotations": False,
                        "tracking.max_missing_frames": 2})
    db = Database(os.path.join(TMP, "t.db"))
    trilhas = db.pending_tracks()
    assert trilhas, "nenhuma trilha capturada"
    crops = db.track_crops(trilhas[0]["id"])
    assert 1 <= len(crops) <= 3, len(crops)
    for c in crops:
        p = os.path.join(TMP, "tracks", c["path"])
        assert cv2.imread(p) is not None, p
        assert len(json.loads(c["face"])) == 15, "landmarks não salvos"
    # a EngineFalsa levanta AssertionError se embed() for chamado; se houve
    # trilha e nenhum erro, a captura de fato não reconheceu
    return (f"{len(trilhas)} trilhas, {len(crops)} recortes com landmarks; "
            "embed() nunca chamado")


@teste
def worker_sigterm_salva_trilhas_em_andamento():
    """`systemctl stop/restart` não pode descartar quem está em cena.

    Prova: `max_missing_frames` altíssimo faz com que NENHUMA trilha termine
    naturalmente. Se algo aparecer no banco, só pode ter vindo do flush
    disparado pelo SIGTERM.
    """
    import signal as sig
    import subprocess
    from core.database import Database

    if sys.platform.startswith("win"):
        # No Windows, send_signal(SIGTERM) vira TerminateProcess: mata o
        # processo na hora, sem rodar handler nenhum, e o código de saída é 1.
        # O encerramento gracioso é logicamente impossível ali — e é
        # dispensável, porque quem para o worker com SIGTERM é o systemd, que
        # só existe no Pi. Pular é a resposta correta; "corrigir" seria
        # afrouxar a asserção e o teste deixaria de provar o que importa.
        return "PULADO no Windows: SIGTERM não é entregável (é TerminateProcess)"

    db_path = os.path.join(TMP, "sigterm.db")
    v = os.path.join(TMP, "sig.avi")
    video_sintetico(v, frames=80)
    cfg_path = os.path.join(TMP, "cfg_sigterm.yaml")
    cfg = yaml.safe_load(open(os.path.join(RAIZ, "config.pi.example.yaml"),
                                    encoding="utf-8"))
    cfg["camera"]["rtsp_url"] = v
    cfg["camera"]["reconnect_delay_seconds"] = 0.2
    cfg["storage"]["db_path"] = db_path
    cfg["storage"]["live_path"] = os.path.join(TMP, "sig-live.jpg")
    cfg["tracking"]["crops_dir"] = os.path.join(TMP, "sig_tracks")
    cfg["tracking"]["max_missing_frames"] = 10 ** 6      # nada encerra sozinho
    cfg["tracking"]["min_track_frames"] = 1
    cfg["worker"]["mode"] = "captura"
    cfg["worker"]["draw_annotations"] = False
    yaml.safe_dump(cfg, open(cfg_path, "w", encoding="utf-8"),
                   allow_unicode=True)

    # engine falsa injetada por sitecustomize, já que roda em outro processo
    shim = os.path.join(TMP, "shim")
    os.makedirs(shim, exist_ok=True)
    with open(os.path.join(shim, "sitecustomize.py"), "w",
              encoding="utf-8") as fh:
        fh.write(
            "import sys, numpy as np\n"
            f"sys.path.insert(0, {RAIZ!r})\n"
            "import core.face_engine as fe\n"
            "def _f(x, y, s=100):\n"
            "    import numpy as np\n"
            "    f = np.zeros(15, np.float32); f[:4] = [x, y, s, s]\n"
            "    f[4:14] = [x+30,y+32, x+70,y+32, x+50,y+52, x+35,y+75, x+65,y+75]\n"
            "    f[14] = 0.99; return f\n"
            "class E:\n"
            "    cosine_threshold = 0.5\n"
            "    def __init__(self, cfg=None): self.n = 0\n"
            "    def detect(self, img):\n"
            "        self.n += 1; return [_f(200, 190)]\n"
            "    def embed(self, i, f): raise AssertionError('captura não reconhece')\n"
            "    def match(self, *a): return None, 0.0\n"
            "fe.FaceEngine = E\n"
        )

    env = dict(os.environ, FACIAL_CONFIG=cfg_path,
               PYTHONPATH=shim + os.pathsep + RAIZ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([sys.executable, "worker.py"], cwd=RAIZ, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    try:
        time.sleep(6)
        assert proc.poll() is None, f"worker morreu sozinho:\n{proc.stdout.read()}"

        db = Database(db_path)
        assert not db.pending_tracks(), \
            "alguma trilha terminou sozinha — o teste não provaria nada"

        proc.send_signal(sig.SIGTERM)
        saida = proc.communicate(timeout=25)[0]
        assert proc.returncode == 0, f"saída suja ({proc.returncode}):\n{saida}"

        trilhas = db.pending_tracks()
        assert trilhas, f"trilha em cena foi PERDIDA no SIGTERM:\n{saida}"
        assert "encerrando com calma" in saida, saida
        assert db.track_crops(trilhas[0]["id"]), "trilha salva sem recortes"
        return (f"{len(trilhas)} trilha(s) em cena preservada(s); "
                f"processo saiu com código 0")
    finally:
        if proc.poll() is None:
            proc.kill()


def _shim_engine(destino, proibir_embed=False):
    """sitecustomize que injeta a EngineFalsa num worker rodando em subprocesso."""
    os.makedirs(destino, exist_ok=True)
    guarda = "        raise AssertionError('captura nao reconhece')\n" if proibir_embed else ""
    with open(os.path.join(destino, "sitecustomize.py"), "w",
              encoding="utf-8") as fh:
        fh.write(
            "import sys, numpy as np\n"
            f"sys.path.insert(0, {RAIZ!r})\n"
            "import core.face_engine as fe\n"
            "def _f(x, y, s=100):\n"
            "    f = np.zeros(15, np.float32); f[:4] = [x, y, s, s]\n"
            "    f[4:14] = [x+30,y+32, x+70,y+32, x+50,y+52, x+35,y+75, x+65,y+75]\n"
            "    f[14] = 0.99; return f\n"
            "class E:\n"
            "    cosine_threshold = 0.5\n"
            "    def __init__(self, cfg=None): self.n = 0\n"
            "    def detect(self, img):\n"
            # rosto que ENTRA e SAI de cena, para as trilhas encerrarem sozinhas
            "        self.n += 1; pos = self.n % 20\n"
            "        return [_f(40 + pos * 22, 190)] if pos < 12 else []\n"
            "    def embed(self, i, f):\n"
            + guarda +
            "        v = np.ones(128, np.float32); v[0] = 2.0\n"
            "        return v / np.linalg.norm(v)\n"
            "    def match(self, vec, m, ids):\n"
            "        return (ids[0], 1.0) if m is not None and len(ids) else (None, 0.0)\n"
            "fe.FaceEngine = E\n"
        )


def _cfg_arquivo(nome, **over):
    cfg = yaml.safe_load(open(os.path.join(RAIZ, "config.pi.example.yaml"),
                                    encoding="utf-8"))
    v = os.path.join(TMP, "modo.avi")
    if not os.path.exists(v):
        video_sintetico(v, frames=80)
    # Cada teste com sua pasta: o status é publicado ao lado do live.jpg, e
    # compartilhar o caminho fazia um teste ler o status do worker de outro.
    pasta = os.path.join(TMP, nome)
    os.makedirs(pasta, exist_ok=True)
    cfg["camera"]["rtsp_url"] = v
    cfg["camera"]["reconnect_delay_seconds"] = 0.2
    cfg["storage"]["db_path"] = os.path.join(pasta, "dados.db")
    cfg["storage"]["snapshots_dir"] = os.path.join(pasta, "snaps")
    cfg["storage"]["live_path"] = os.path.join(pasta, "live.jpg")
    cfg["tracking"]["crops_dir"] = os.path.join(pasta, "tracks")
    cfg["tracking"]["max_missing_frames"] = 2
    cfg["worker"]["draw_annotations"] = False
    cfg["worker"]["mode_check_seconds"] = 2   # deixa o teste rápido
    for k, val in over.items():
        sec, _, chave = k.partition(".")
        cfg[sec][chave] = val
    caminho = os.path.join(TMP, f"{nome}.yaml")
    yaml.safe_dump(cfg, open(caminho, "w", encoding="utf-8"),
                   allow_unicode=True)
    return caminho


def _subir_worker(cfg_path, extra_args=(), proibir_embed=False):
    import subprocess
    shim = os.path.join(TMP, "shim_modo")
    _shim_engine(shim, proibir_embed)
    env = dict(os.environ, FACIAL_CONFIG=cfg_path,
               PYTHONPATH=shim + os.pathsep + RAIZ, PYTHONUNBUFFERED="1")
    return subprocess.Popen([sys.executable, "worker.py", *extra_args],
                            cwd=RAIZ, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


@teste
def modo_cli_fixa_e_ignora_o_config():
    """--mode tem precedência e desliga a troca automática."""
    import signal as sig
    cfg_path = _cfg_arquivo("cli", **{"worker.mode": "captura"})
    proc = _subir_worker(cfg_path, ["--mode", "realtime"])
    status_file = os.path.join(TMP, "cli", "facial-status.json")
    try:
        time.sleep(4)
        assert proc.poll() is None, proc.stdout.read()
        status = json.load(open(status_file, encoding="utf-8"))
        assert status["mode"] == "realtime", status
        assert status["fixo"] is True, status

        # config diz "captura", mas o CLI mandou: não pode trocar
        time.sleep(6)
        status = json.load(open(status_file, encoding="utf-8"))
        assert status["mode"] == "realtime", "trocou apesar de --mode"
        proc.send_signal(sig.SIGTERM)
        saida = proc.communicate(timeout=25)[0]
        assert "modo inicial: realtime (de --mode)" in saida, saida
        return "config pedia captura; --mode realtime prevaleceu e não trocou"
    finally:
        if proc.poll() is None:
            proc.kill()


@teste
def modo_troca_a_quente_sem_reiniciar():
    """Editar worker.mode no config troca o laço com o processo em execução."""
    import signal as sig
    from core.database import Database
    cfg_path = _cfg_arquivo("hot", **{"worker.mode": "captura",
                                      "tracking.max_missing_frames": 2})
    proc = _subir_worker(cfg_path)
    status_file = os.path.join(TMP, "hot", "facial-status.json")
    try:
        time.sleep(5)
        assert proc.poll() is None, proc.stdout.read()
        st = json.load(open(status_file, encoding="utf-8"))
        assert st["mode"] == "captura" and st["fixo"] is False, st

        db = Database(os.path.join(TMP, "hot", "dados.db"))
        trilhas_antes = len(db.pending_tracks())
        assert trilhas_antes > 0, "captura não gravou nada antes da troca"

        # cadastra alguém para o realtime ter o que reconhecer
        pid = db.add_person("Maria")
        db.add_embedding(pid, EngineFalsa().embed(None, None))

        # troca pelo mesmo caminho que a pessoa usaria
        cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
        cfg["worker"]["mode"] = "realtime"
        cfg["worker"]["min_interval_seconds"] = 0.05
        cfg["worker"]["process_every_n_frames"] = 1
        cfg["worker"]["event_cooldown_seconds"] = 0.3
        yaml.safe_dump(cfg, open(cfg_path, "w", encoding="utf-8"),
                   allow_unicode=True)

        time.sleep(7)
        st = json.load(open(status_file, encoding="utf-8"))
        assert st["mode"] == "realtime", f"não trocou: {st}"
        assert db.list_events(limit=5), "realtime não gerou eventos após a troca"
        assert len(db.pending_tracks()) >= trilhas_antes, \
            "trilhas pendentes sumiram na transição"

        # A troca a quente já foi provada acima, pelo estado publicado e pelo
        # banco. O que vem agora é só a confirmação no log — e ela depende de
        # encerramento gracioso, que no Windows não existe: send_signal(SIGTERM)
        # vira TerminateProcess, mata sem rodar handler e a saída pendente se
        # perde. Asserção sobre log post-mortem, ali, testaria o sistema
        # operacional, não o worker.
        proc.send_signal(sig.SIGTERM)
        saida = proc.communicate(timeout=25)[0]
        if sys.platform.startswith("win"):
            return ("captura -> realtime sem reiniciar; trilhas preservadas "
                    "(log de encerramento não conferido: SIGTERM no Windows "
                    "não é gracioso)")
        assert "captura -> realtime" in saida, saida
        assert proc.returncode == 0
        return ("captura -> realtime sem reiniciar; trilhas preservadas e "
                "eventos passaram a ser gerados")
    finally:
        if proc.poll() is None:
            proc.kill()


@teste
def modo_invalido_no_config_nao_derruba_o_worker():
    import worker as w
    cfg_path = _cfg_arquivo("inval", **{"worker.mode": "realtime"})
    os.environ["FACIAL_CONFIG"] = cfg_path
    assert w.modo_do_config("realtime") == "realtime"

    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    cfg["worker"]["mode"] = "turbo"
    yaml.safe_dump(cfg, open(cfg_path, "w", encoding="utf-8"),
                   allow_unicode=True)
    assert w.modo_do_config("captura") == "captura", "valor inválido mudou o modo"

    with open(cfg_path, "w", encoding="utf-8") as fh:   # YAML corrompido
        fh.write("worker: [isto: nao: e: valido\n")
    assert w.modo_do_config("captura") == "captura", "YAML quebrado mudou o modo"
    return "valor inválido e YAML corrompido mantêm o modo atual"


@teste
def set_mode_edita_preservando_comentarios():
    import subprocess
    cfg_path = _cfg_arquivo("setm", **{"worker.mode": "realtime"})
    # o set_mode preserva o arquivo; usamos o exemplo comentado como origem
    origem = open(os.path.join(RAIZ, "config.pi.example.yaml"), encoding="utf-8").read()
    open(cfg_path, "w", encoding="utf-8").write(origem)
    comentarios_antes = origem.count("#")

    env = dict(os.environ, FACIAL_CONFIG=cfg_path, PYTHONPATH=RAIZ)
    # O exemplo vem em captura (o modo da escola); vai para realtime antes,
    # para a troca abaixo ser uma troca de verdade.
    subprocess.run([sys.executable, "scripts/set_mode.py", "realtime"],
                   cwd=RAIZ, env=env, capture_output=True, text=True)
    meio = open(cfg_path, encoding="utf-8").read()
    assert yaml.safe_load(meio)["worker"]["mode"] == "realtime", meio[:200]
    assert meio.count("#") == comentarios_antes, "perdeu comentários do config"

    r = subprocess.run([sys.executable, "scripts/set_mode.py", "captura"],
                       cwd=RAIZ, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    depois = open(cfg_path, encoding="utf-8").read()
    assert yaml.safe_load(depois)["worker"]["mode"] == "captura", depois[:200]
    assert depois.count("#") == comentarios_antes, "perdeu comentários do config"
    assert "facial-batch.timer" in r.stdout, r.stdout

    r2 = subprocess.run([sys.executable, "scripts/set_mode.py"],
                        cwd=RAIZ, env=env, capture_output=True, text=True)
    assert "worker.mode = captura" in r2.stdout, r2.stdout
    return f"trocou para captura preservando os {comentarios_antes} comentários"


@teste
def cadastro_usa_o_frame_do_worker_quando_ele_esta_no_ar():
    """Com webcam USB o dispositivo é exclusivo: a API não pode abri-lo.

    Aqui a "câmera" é um caminho inexistente — se a API tentasse abri-la,
    falharia. Ela só funciona se estiver consumindo o frame publicado.
    """
    import importlib
    import core.face_engine as fe

    escrever_config(**{"camera.rtsp_url": "/dev/video-inexistente"})
    fe.FaceEngine = lambda cfg: EngineFalsa(cfg)
    api = importlib.import_module("api")
    importlib.reload(api)

    # worker parado: sem frame publicado -> cai no caminho da câmera (que falha)
    if api.FRAME_PATH.exists():
        api.FRAME_PATH.unlink()
    assert api._frame_do_worker() is None
    h = api.health()
    assert h["enroll_source"] == "camera", h

    # worker publicando: a API usa o frame dele
    quadro = np.full((480, 640, 3), 90, np.uint8)
    cv2.imwrite(str(api.FRAME_PATH), quadro)
    assert api._frame_do_worker() is not None
    assert api.health()["enroll_source"] == "worker"

    frame, origem = api.frame_para_cadastro()
    assert origem == "worker" and frame.shape == (480, 640, 3), (origem, frame)

    resp = api.enroll_start(api.StartReq(name="Teste USB"))
    sid = resp["session_id"]
    cap = api.enroll_capture(api.SessionReq(session_id=sid))
    assert cap["ok"] and cap["count"] == 1, cap
    fim = api.enroll_finish(api.SessionReq(session_id=sid))
    assert fim["captured"] == 1 and fim["name"] == "Teste USB", fim

    # frame velho é ignorado: melhor não cadastrar do que cadastrar imagem antiga
    os.utime(api.FRAME_PATH, (0, 0))
    assert api._frame_do_worker() is None, "frame velho deveria ser descartado"
    return ("preview e captura funcionaram sem abrir a câmera; "
            "frame velho é descartado")


def _api_cliente(nome="api", host="127.0.0.1", **over):
    """Sobe a API com engine falsa e frame vindo de 'worker'. Devolve (client, cfg).

    `host` é o IP que a API verá como origem da requisição. O padrão é
    127.0.0.1 porque a autenticação por exposição libera a máquina local, e
    estes testes exercitam funcionalidade, não credencial. Os testes de
    autenticação passam um IP remoto de propósito.

    `over` aceita chaves "secao.chave" para mexer no config (ex.: api.token).
    """
    import importlib
    import core.config as cc
    import core.face_engine as fe

    pasta = os.path.join(TMP, nome)
    os.makedirs(pasta, exist_ok=True)
    cfg = yaml.safe_load(open(os.path.join(RAIZ, "config.pi.example.yaml"),
                                    encoding="utf-8"))
    cfg["storage"]["db_path"] = os.path.join(pasta, "dados.db")
    cfg["storage"]["snapshots_dir"] = os.path.join(pasta, "snaps")
    cfg["storage"]["live_path"] = os.path.join(pasta, "live.jpg")
    for k, v in over.items():
        sec, _, chave = k.partition(".")
        cfg.setdefault(sec, {})[chave] = v
    caminho = os.path.join(pasta, "cfg.yaml")
    yaml.safe_dump(cfg, open(caminho, "w", encoding="utf-8"),
                   allow_unicode=True)
    os.environ["FACIAL_CONFIG"] = caminho
    cc._cache = None

    class E:
        cosine_threshold = 0.5

        def __init__(self, c=None):
            self.k = 0

        def detect(self, img):
            return [face_em(200, 150, 120)]

        def best_face(self, fs):
            return fs[0] if fs else None

        def embed(self, img, f):
            self.k += 1
            v = np.zeros(128, np.float32)
            v[0] = 1.0
            v[self.k % 40 + 1] = 0.05 * (self.k % 3)
            return v / np.linalg.norm(v)

        def match(self, v, m, ids):
            if m is None or not len(ids):
                return None, 0.0
            s = m @ v
            i = int(np.argmax(s))
            return ids[i], float(s[i])

    fe.FaceEngine = E
    # o frame limpo do worker fica ao lado do live.jpg
    cv2.imwrite(os.path.join(pasta, "facial-frame.jpg"),
                np.random.RandomState(3).randint(0, 255, (480, 640, 3), dtype=np.uint8))

    api = importlib.import_module("api")
    importlib.reload(api)
    from fastapi.testclient import TestClient
    return TestClient(api.app, client=(host, 45678)), pasta


@teste
def api_gestao_de_amostras_por_pessoa():
    """Ver, adicionar e excluir amostras, renomear, e cascata na exclusão."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, pasta = _api_cliente("amostras")

    # cadastro completo -> cada embedding com sua foto
    sid = c.post("/enroll/start", json={"name": "Maria"}).json()["session_id"]
    for _ in range(4):
        assert c.post("/enroll/capture", json={"session_id": sid}).json()["ok"]
    fin = c.post("/enroll/finish", json={"session_id": sid}).json()
    pid = fin["id"]
    assert fin["captured"] == 4
    assert not os.path.isdir(os.path.join(pasta, "snaps", "enroll", sid)), \
        "pasta temporária da sessão não foi limpa"

    det = c.get(f"/people/{pid}/samples").json()
    assert len(det["samples"]) == 4 and det["sem_foto"] == 0
    for a in det["samples"]:
        assert a["snapshot_url"] and "amostras/" in a["snapshot_url"], a
        assert a["quality"] is not None, "nitidez não calculada"
        assert a["similaridade_maxima"] is not None, "redundância não calculada"
        assert c.get(a["snapshot_url"]).status_code == 200, a["snapshot_url"]

    # reforçar cadastro depois
    add = c.post(f"/people/{pid}/samples").json()
    assert add["ok"] and add["total"] == 5, add

    # excluir uma amostra some com o registro E com a foto
    alvo = det["samples"][0]
    arq = os.path.join(pasta, "snaps", alvo["snapshot_url"].split("/snapshots/")[1])
    assert os.path.exists(arq)
    r = c.delete(f"/embeddings/{alvo['id']}")
    assert r.status_code == 200 and r.json()["restantes"] == 4, r.text
    assert not os.path.exists(arq), "foto da amostra excluída ficou no disco"

    # renomear, com validações
    assert c.patch(f"/people/{pid}", json={"name": "Maria Silva"}).status_code == 200
    assert c.patch(f"/people/{pid}", json={"name": "  "}).status_code == 400
    assert c.patch("/people/99999", json={"name": "X"}).status_code == 404

    # excluir a pessoa remove a pasta de amostras dela
    dir_pessoa = os.path.join(pasta, "snaps", "amostras", str(pid))
    assert os.path.isdir(dir_pessoa)
    r = c.delete(f"/people/{pid}")
    assert r.status_code == 200 and r.json()["fotos_removidas"] >= 1, r.text
    assert not os.path.isdir(dir_pessoa), "pasta de amostras ficou no disco"
    return ("cadastro com foto por amostra, nitidez, redundância, reforço, "
            "exclusão individual e cascata")


@teste
def api_trava_a_exclusao_da_ultima_amostra():
    """Pessoa sem embedding nunca seria reconhecida, mas seguiria na lista."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, _ = _api_cliente("ultima")
    sid = c.post("/enroll/start", json={"name": "Solo"}).json()["session_id"]
    assert c.post("/enroll/capture", json={"session_id": sid}).json()["ok"]
    pid = c.post("/enroll/finish", json={"session_id": sid}).json()["id"]

    unica = c.get(f"/people/{pid}/samples").json()["samples"][0]["id"]
    r = c.delete(f"/embeddings/{unica}")
    assert r.status_code == 409, f"deveria recusar com 409, veio {r.status_code}"
    assert "última" in r.json()["detail"].lower(), r.json()
    assert c.get(f"/people/{pid}/samples").json()["samples"], "apagou mesmo assim"
    return "409 ao tentar remover a única amostra; cadastro preservado"


@teste
def api_migra_banco_antigo_sem_perder_cadastro():
    """Banco criado antes das colunas novas precisa continuar funcionando."""
    import sqlite3
    pasta = os.path.join(TMP, "migracao")
    os.makedirs(pasta, exist_ok=True)
    caminho = os.path.join(pasta, "velho.db")

    con = sqlite3.connect(caminho)
    con.executescript("""
        CREATE TABLE people (id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL, created_at REAL NOT NULL);
        CREATE TABLE embeddings (id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL, vec BLOB NOT NULL);
        CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, person_id INTEGER,
            name TEXT NOT NULL, score REAL NOT NULL, ts REAL NOT NULL,
            snapshot_path TEXT, is_known INTEGER NOT NULL);
    """)
    v = np.ones(128, np.float32)
    v /= np.linalg.norm(v)
    con.execute("INSERT INTO people(name,created_at) VALUES('Antiga',?)", (time.time(),))
    con.execute("INSERT INTO embeddings(person_id,vec) VALUES(1,?)", (v.tobytes(),))
    con.commit()
    con.close()

    from core.database import Database
    db = Database(caminho)                      # dispara a migração
    pessoas = db.list_people()
    assert len(pessoas) == 1 and pessoas[0]["embeddings"] == 1, pessoas
    amostras = db.list_embeddings(pessoas[0]["id"])
    assert len(amostras) == 1 and amostras[0]["snapshot_path"] is None
    assert np.allclose(amostras[0]["vec"], v), "vetor antigo corrompido"
    # e o banco migrado aceita os campos novos
    eid = db.add_embedding(pessoas[0]["id"], v, "amostras/1/x.jpg", 123.4)
    nova = [a for a in db.list_embeddings(pessoas[0]["id"]) if a["id"] == eid][0]
    assert nova["snapshot_path"] == "amostras/1/x.jpg" and nova["quality"] == 123.4
    return "cadastro e vetor preservados; colunas novas adicionadas sem perda"


@teste
def api_presenca_une_as_duas_origens_e_avisa_quando_incompleta():
    """O endpoint de chamada, com os pontos que um integrador precisa confiar."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, pasta = _api_cliente("presenca")
    from core.database import Database
    db = Database(os.path.join(pasta, "dados.db"))

    ana = db.add_person("Ana")
    bruno = db.add_person("Bruno")
    db.add_person("Carla")                       # cadastrada, não aparece

    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    crop = [{"path": "x.jpg", "quality": 1.0, "face": "[]"}]

    # Ana vem do modo CAPTURA (trilha processada), 2 passagens
    for h in (7.5, 7.7):
        tid = db.add_track(meia + h * 3600, meia + h * 3600 + 1, 9, crop)
        db.resolve_track(tid, ana, "Ana", 0.81, "[]")
    # Bruno vem do modo REALTIME (evento) — a versão antiga do attendance()
    # ignorava esta origem e devolveria chamada sem ele
    db.add_event(bruno, "Bruno", 0.74, "b.jpg", 1)

    r = c.get("/attendance")
    assert r.status_code == 200, r.text
    d = r.json()
    nomes = {p["nome"] for p in d["presentes"]}
    assert nomes == {"Ana", "Bruno"}, f"origens não unidas: {nomes}"
    ana_linha = next(p for p in d["presentes"] if p["nome"] == "Ana")
    assert ana_linha["passagens"] == 2 and "captura" in ana_linha["fontes"]
    bruno_linha = next(p for p in d["presentes"] if p["nome"] == "Bruno")
    assert "realtime" in bruno_linha["fontes"], bruno_linha
    assert [n["nome"] for n in d["ausentes"]] == ["Carla"]
    # quem não foi detectado aparece com origem explícita, não como "ausente" seco
    assert d["ausentes"][0]["origem"] == "nao_identificado"
    assert d["ausentes"][0]["detectado_pelo_sistema"] is False
    assert d["completo"] is True and d["trilhas_pendentes"] == 0
    assert d["total_cadastrados"] == 3 and d["total_presentes"] == 2
    assert d["conferida"] is False, "sem fechamento não pode constar como conferida"
    assert d["aviso"], "chamada não conferida deve avisar"

    # trilha pendente => chamada INCOMPLETA (o campo mais importante)
    db.add_track(meia + 8 * 3600, meia + 8 * 3600 + 1, 5, crop)
    d2 = c.get("/attendance").json()
    assert d2["completo"] is False and d2["trilhas_pendentes"] == 1, d2

    # janela de horário: Ana entrou 7:30, filtro a partir das 7:45 a exclui
    d3 = c.get("/attendance", params={"inicio": "07:45"}).json()
    assert "Ana" not in {p["nome"] for p in d3["presentes"]}, d3["presentes"]

    # validações de entrada
    assert c.get("/attendance", params={"dia": "20/08/2026"}).status_code == 400
    assert c.get("/attendance", params={"inicio": "25:00"}).status_code == 400
    assert c.get("/attendance", params={"inicio": "10:00", "fim": "09:00"}).status_code == 400

    # dia sem movimento devolve estrutura válida e vazia, não erro
    d4 = c.get("/attendance", params={"dia": "2020-01-01"}).json()
    assert d4["total_presentes"] == 0 and len(d4["ausentes"]) == 3
    assert d4["periodo"]["dia"] == "2020-01-01"
    return ("une captura+realtime, sinaliza chamada incompleta, filtra por "
            "horário e recusa entrada inválida")


@teste
def api_presentes_entrega_lista_enxuta_e_diz_o_quanto_confiar():
    """A rota da merenda: matrícula + nome, e os sinais de confiança.

    O risco desta rota é a cozinha ler o total sem olhar `meta`. O teste
    fixa que `completo` cai quando há trilha pendente e que quem está sem
    matrícula aparece na lista (almoça), contado em `sem_aluno_id`.
    """
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, pasta = _api_cliente("presentes", **{"escola.id": "ESC-TESTE"})
    from core.database import Database
    db = Database(os.path.join(pasta, "dados.db"))

    ana = db.add_person("Ana")
    db.set_person_aluno_id(ana, "2026/0142")
    bruno = db.add_person("Bruno")               # sem matrícula, de propósito
    db.add_person("Carla")                       # cadastrada, não apareceu

    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    dia = time.strftime("%Y-%m-%d", time.localtime(meia))
    crop = [{"path": "x.jpg", "quality": 1.0, "face": "[]"}]

    tid = db.add_track(meia + 7.5 * 3600, meia + 7.5 * 3600 + 1, 9, crop)
    db.resolve_track(tid, ana, "Ana", 0.81, "[]")
    db.add_event(bruno, "Bruno", 0.74, "b.jpg", 1)

    d = c.get("/attendance/presentes").json()
    assert d["dia"] == dia, d
    # Quem consome recebe de várias escolas e separa por este campo. Sem ele,
    # a única pista de origem seria o IP — que muda quando a escola troca de
    # rede, e aí a merenda de uma escola vira a da outra.
    assert d["escola_id"] == "ESC-TESTE", d
    assert d["total"] == 2 and len(d["presentes"]) == 2, d
    # só os dois campos pedidos: campo a mais vira acoplamento do outro lado
    assert all(set(p) == {"aluno_id", "nome"} for p in d["presentes"]), d["presentes"]
    assert [p["nome"] for p in d["presentes"]] == ["Ana", "Bruno"], "fora de ordem"
    assert d["presentes"][0]["aluno_id"] == "2026/0142"
    assert d["presentes"][1]["aluno_id"] is None, "sem matrícula não pode sumir"
    assert d["meta"] == {"conferida": False, "completo": True, "sem_aluno_id": 1}, d

    # trilha pendente: ainda pode haver gente que passou e não entrou na lista
    pendente = db.add_track(meia + 8 * 3600, meia + 8 * 3600 + 1, 5, crop)
    assert c.get("/attendance/presentes").json()["meta"]["completo"] is False

    # Sem escola no config: null, igual ao /health — não string vazia num
    # lugar e null no outro.
    c_sem, _ = _api_cliente("presentes_sem_escola")
    assert c_sem.get("/attendance/presentes").json()["escola_id"] is None
    assert c_sem.get("/health").json()["escola_id"] is None
    # volta para a API desta escola (o _api_cliente recarrega o módulo)
    c, _ = _api_cliente("presentes", **{"escola.id": "ESC-TESTE"})

    # fechar a chamada é o que torna `conferida` verdadeiro
    db.resolve_track(pendente, None, "Desconhecido", 0.3, "[]")
    assert c.post("/attendance/close",
                  json={"dia": dia, "autor": "Operador"}).status_code == 200
    d2 = c.get("/attendance/presentes").json()
    assert d2["meta"]["conferida"] is True, d2
    assert d2["total"] == 2, d2

    # dia inválido falha na entrada, não devolve lista vazia parecendo verdade
    assert c.get("/attendance/presentes", params={"dia": "18/11/2026"}).status_code == 400
    # dia sem movimento: estrutura válida e vazia
    d3 = c.get("/attendance/presentes", params={"dia": "2020-01-01"}).json()
    assert d3["total"] == 0 and d3["presentes"] == [], d3
    return ("devolve só matrícula+nome em ordem alfabética, mantém quem está "
            "sem matrícula e sinaliza incompleta/não conferida")


@teste
def api_chamada_correcao_manual_preserva_o_automatico():
    """A correção não pode sobrescrever o que o reconhecimento detectou.

    É dessa diferença que sai a medida de acerto do sistema: presente marcado
    à mão = falso negativo; ausente marcado à mão = falso positivo.
    """
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, pasta = _api_cliente("chamada")
    from core.database import Database
    db = Database(os.path.join(pasta, "dados.db"))

    ana = db.add_person("Ana")
    bruno = db.add_person("Bruno")
    carla = db.add_person("Carla")

    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    dia = time.strftime("%Y-%m-%d", time.localtime(meia))
    crop = [{"path": "x.jpg", "quality": 1.0, "face": "[]"}]

    # Ana e Bruno detectados; Carla não
    for pid, nome in ((ana, "Ana"), (bruno, "Bruno")):
        tid = db.add_track(meia + 7.5 * 3600, meia + 7.5 * 3600 + 1, 9, crop)
        db.resolve_track(tid, pid, nome, 0.8, "[]")

    d = c.get("/attendance", params={"dia": dia}).json()
    assert d["total_presentes"] == 2 and len(d["ausentes"]) == 1
    assert d["conferida"] is False and d["aviso"], d
    assert {p["origem"] for p in d["presentes"]} == {"automatico"}

    # Carla veio mas o sistema não pegou -> falso negativo
    r = c.post("/attendance/override", json={
        "dia": dia, "person_id": carla, "presente": True,
        "motivo": "chegou antes da câmera", "autor": "Operador"})
    assert r.status_code == 200, r.text
    # Bruno foi identificado por engano -> falso positivo
    assert c.post("/attendance/override", json={
        "dia": dia, "person_id": bruno, "presente": False,
        "autor": "Operador"}).status_code == 200

    d = c.get("/attendance", params={"dia": dia}).json()
    nomes_presentes = {p["nome"] for p in d["presentes"]}
    assert nomes_presentes == {"Ana", "Carla"}, nomes_presentes
    assert {p["nome"] for p in d["ausentes"]} == {"Bruno"}
    assert d["correcoes"] == {"marcados_presentes": 1, "marcados_ausentes": 1,
                              "total": 2}, d["correcoes"]

    carla_linha = next(p for p in d["presentes"] if p["nome"] == "Carla")
    assert carla_linha["origem"] == "manual_presente"
    assert carla_linha["detectado_pelo_sistema"] is False
    assert carla_linha["correcao"]["motivo"] == "chegou antes da câmera"
    assert carla_linha["correcao"]["autor"] == "Operador"

    bruno_linha = d["ausentes"][0]
    assert bruno_linha["origem"] == "manual_ausente"
    # o detectado original SOBREVIVE — é a evidência que mede o erro
    assert bruno_linha["detectado_pelo_sistema"] is True
    assert bruno_linha["melhor_score"] == 0.8, "score automático foi perdido"

    # desfazer volta ao automático
    assert c.delete("/attendance/override",
                    params={"dia": dia, "person_id": bruno}).json()["removidas"] == 1
    d = c.get("/attendance", params={"dia": dia}).json()
    assert "Bruno" in {p["nome"] for p in d["presentes"]}
    assert next(p for p in d["presentes"]
                if p["nome"] == "Bruno")["origem"] == "automatico"
    return ("correção prevalece na chamada, detecção original preservada, "
            "e os dois tipos de erro contados separadamente")


@teste
def api_chamada_fechamento_trava_edicao_e_exige_lote_vazio():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, pasta = _api_cliente("fechar")
    from core.database import Database
    db = Database(os.path.join(pasta, "dados.db"))
    ana = db.add_person("Ana")
    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    dia = time.strftime("%Y-%m-%d", time.localtime(meia))
    crop = [{"path": "x.jpg", "quality": 1.0, "face": "[]"}]

    # trilha PENDENTE deve impedir o fechamento: fecharia chamada incompleta
    db.add_track(meia + 7 * 3600, meia + 7 * 3600 + 1, 5, crop)
    r = c.post("/attendance/close", json={"dia": dia, "autor": "Operador"})
    assert r.status_code == 409, f"deixou fechar com pendência: {r.status_code}"
    assert "recognize_batch" in r.json()["detail"], r.json()

    # resolvida a pendência, fecha
    pend = db.pending_tracks()[0]
    db.resolve_track(pend["id"], ana, "Ana", 0.9, "[]")
    r = c.post("/attendance/close", json={"dia": dia, "autor": "Operador"})
    assert r.status_code == 200, r.text

    d = c.get("/attendance", params={"dia": dia}).json()
    assert d["conferida"] is True and d["fechamento"]["autor"] == "Operador"
    assert d["aviso"] is None, "chamada conferida não deveria avisar"

    # fechada não aceita mais correção
    assert c.post("/attendance/override", json={
        "dia": dia, "person_id": ana, "presente": False}).status_code == 409
    assert c.delete("/attendance/override",
                    params={"dia": dia, "person_id": ana}).status_code == 409

    # reabrir libera
    assert c.delete("/attendance/close", params={"dia": dia}).json()["reaberta"] == 1
    assert c.post("/attendance/override", json={
        "dia": dia, "person_id": ana, "presente": False}).status_code == 200

    # validações de entrada
    assert c.post("/attendance/override", json={
        "dia": "20/08/2026", "person_id": ana, "presente": True}).status_code == 400
    assert c.post("/attendance/override", json={
        "dia": dia, "person_id": 99999, "presente": True}).status_code == 404
    return ("pendência bloqueia o fechamento; fechada recusa edição; "
            "reabrir libera; entrada inválida recusada")


@teste
def migracao_de_matricula_para_aluno_id_nao_perde_dado():
    """O Pi tem banco em produção: a troca de campo tem que ser aditiva.

    Simula um banco da versão anterior — `people` com `matricula` e sem
    `aluno_id` — e abre com o código de hoje. O que estava digitado tem que
    aparecer no campo novo, e o antigo tem que continuar intacto: se o
    backfill estiver errado, descobrir isso aqui custa um teste; descobrir
    no Pi custa o cadastro de todo mundo.
    """
    import sqlite3

    from core.database import Database

    caminho = os.path.join(TMP, "migracao-aluno-id.db")
    con = sqlite3.connect(caminho)
    con.execute("CREATE TABLE people(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "name TEXT NOT NULL, created_at REAL, matricula TEXT)")
    con.execute("INSERT INTO people(name, created_at, matricula) "
                "VALUES('Ana', 1.0, '2026/0142')")
    con.execute("INSERT INTO people(name, created_at, matricula) "
                "VALUES('Bruno', 2.0, NULL)")
    con.commit()
    con.close()

    db = Database(caminho)
    pessoas = {p["name"]: p for p in db.list_people()}
    assert pessoas["Ana"]["aluno_id"] == "2026/0142", pessoas["Ana"]
    assert pessoas["Bruno"]["aluno_id"] is None, pessoas["Bruno"]
    # a busca pelo campo novo encontra o valor que veio do antigo
    assert db.person_by_aluno_id("2026/0142")["name"] == "Ana"

    con = sqlite3.connect(caminho)
    con.row_factory = sqlite3.Row
    colunas = {r["name"] for r in con.execute("PRAGMA table_info(people)")}
    assert {"matricula", "aluno_id"} <= colunas, colunas
    antigo = con.execute("SELECT matricula FROM people WHERE name='Ana'").fetchone()
    assert antigo["matricula"] == "2026/0142", "a coluna antiga foi mexida"
    con.close()

    # abrir de novo não pode sobrescrever um ID já corrigido com o valor
    # velho da matrícula — migração que roda duas vezes tem que ser inócua
    db.set_person_aluno_id(pessoas["Ana"]["id"], "A-99")
    db2 = Database(caminho)
    assert db2.person_by_aluno_id("A-99") is not None, "backfill rodou de novo"
    return ("aluno_id recebe o valor da matrícula, a coluna antiga fica "
            "intacta e reabrir o banco não desfaz correção")


@teste
def aluno_id_normalizacao_e_unicidade():
    """A matrícula é a chave de casamento com o sistema da escola."""
    from core.database import (Database, AlunoIdDuplicado,
                               normalizar_aluno_id)

    # Normaliza só ruído de digitação. NÃO valida formato: a versão anterior
    # deste campo filtrava por dígito e exigia 12 caracteres, com base numa
    # suposição sobre o ID INEP que se mostrou errada duas vezes. Matrícula
    # com letra, barra ou prefixo tem que sobreviver.
    assert normalizar_aluno_id("  2026/0142  ") == "2026/0142"
    assert normalizar_aluno_id("ABC-123") == "ABC-123"
    assert normalizar_aluno_id("turma  A  17") == "turma A 17"
    assert normalizar_aluno_id("") is None
    assert normalizar_aluno_id(None) is None
    assert normalizar_aluno_id("   ") is None
    # zero à esquerda tem que sobreviver — daí TEXT e não INTEGER
    assert normalizar_aluno_id("000123456789") == "000123456789"

    pasta = os.path.join(TMP, "aluno_id")
    os.makedirs(pasta, exist_ok=True)
    db = Database(os.path.join(pasta, "dados.db"))

    ana = db.add_person("Ana", "000123456789")
    assert db.get_person(ana)["aluno_id"] == "000123456789"
    achado = db.person_by_aluno_id(" 000123456789 ")   # busca normaliza também
    assert achado and achado["id"] == ana

    # duplicidade recusada, tanto no cadastro novo...
    try:
        db.add_person("Outra", "000123456789")
        raise AssertionError("aceitou matrícula duplicada no cadastro")
    except AlunoIdDuplicado as exc:
        assert exc.person_id == ana and "Ana" in str(exc)
    # ...quanto na edição
    bruno = db.add_person("Bruno")
    assert db.get_person(bruno)["aluno_id"] is None
    try:
        db.set_person_aluno_id(bruno, "000123456789")
        raise AssertionError("aceitou duplicada na edição")
    except AlunoIdDuplicado:
        pass

    # atribuir o próprio valor de novo é permitido (não é conflito consigo)
    assert db.set_person_aluno_id(ana, "000123456789") == "000123456789"
    # limpar é permitido, e libera o valor
    assert db.set_person_aluno_id(ana, "") is None
    assert db.set_person_aluno_id(bruno, "000123456789") == "000123456789"
    # matrícula alfanumérica é aceita e fica única também
    carla = db.add_person("Carla", "2026/0142")
    assert db.get_person(carla)["aluno_id"] == "2026/0142"
    # vários sem matrícula coexistem — o índice único é PARCIAL, senão o
    # segundo NULL bateria com o primeiro. Ana ficou sem no passo acima.
    db.add_person("Diana")
    sem_id = [p["name"] for p in db.list_people() if not p["aluno_id"]]
    assert sorted(sem_id) == ["Ana", "Diana"], sem_id
    return ("espaços normalizados, formato livre (letra e barra aceitas), "
            "zero à esquerda preservado, duplicidade recusada, vários sem "
            "matrícula coexistem")


@teste
def api_aluno_id_na_chamada_e_busca():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, pasta = _api_cliente("alunoidapi")
    from core.database import Database
    db = Database(os.path.join(pasta, "dados.db"))
    ana = db.add_person("Ana", "000123456789")
    db.add_person("Bruno")            # sem matrícula

    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    dia = time.strftime("%Y-%m-%d", time.localtime(meia))
    tid = db.add_track(meia + 7.5 * 3600, meia + 7.5 * 3600 + 1, 9,
                       [{"path": "x.jpg", "quality": 1.0, "face": "[]"}])
    db.resolve_track(tid, ana, "Ana", 0.8, "[]")

    d = c.get("/attendance", params={"dia": dia}).json()
    assert d["sem_aluno_id"] == 1, d["sem_aluno_id"]
    presente = d["presentes"][0]
    assert presente["aluno_id"] == "000123456789", presente
    assert d["ausentes"][0]["aluno_id"] is None

    # busca pela matrícula — porta de entrada do outro sistema
    r = c.get("/people/by-aluno-id/000123456789")
    assert r.status_code == 200 and r.json()["name"] == "Ana", r.text
    assert c.get("/people/by-aluno-id/999999999999").status_code == 404

    # matrícula com BARRA precisa funcionar na rota: o formato não foi
    # confirmado, e "2026/0142" é comum. Daí o :path no parâmetro.
    bruno = next(p["id"] for p in db.list_people() if p["name"] == "Bruno")
    assert c.patch(f"/people/{bruno}",
                   json={"aluno_id": "2026/0142"}).status_code == 200
    r = c.get("/people/by-aluno-id/2026/0142")
    assert r.status_code == 200 and r.json()["name"] == "Bruno", r.text

    # duplicidade recusada na edição
    assert c.patch(f"/people/{bruno}",
                   json={"aluno_id": "000123456789"}).status_code == 409

    # Formato livre: nada de aviso inventado. A versão anterior devolvia
    # "aviso" quando o valor não tinha 12 dígitos, com base numa suposição.
    r = c.patch(f"/people/{bruno}", json={"aluno_id": "123"})
    assert r.status_code == 200 and "aviso" not in r.json(), r.json()

    # nome sozinho não mexe na matrícula
    r = c.patch(f"/people/{bruno}", json={"name": "Bruno Lima"})
    assert r.status_code == 200 and "aluno_id" not in r.json()
    assert db.get_person(bruno)["aluno_id"] == "123", "nome mexeu na matrícula"
    return ("matrícula na chamada, contagem de faltantes, busca com barra e "
            "duplicidade recusada")


@teste
def api_token_opcional_protege_sem_trancar_o_health():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    import importlib
    import core.config as cc

    pasta = os.path.join(TMP, "token")
    os.makedirs(pasta, exist_ok=True)
    cfg = yaml.safe_load(open(os.path.join(RAIZ, "config.pi.example.yaml"),
                                    encoding="utf-8"))
    cfg["storage"]["db_path"] = os.path.join(pasta, "dados.db")
    cfg["storage"]["snapshots_dir"] = os.path.join(pasta, "snaps")
    cfg["storage"]["live_path"] = os.path.join(pasta, "live.jpg")
    cfg["api"]["token"] = "segredo-de-teste"
    caminho = os.path.join(pasta, "cfg.yaml")
    yaml.safe_dump(cfg, open(caminho, "w", encoding="utf-8"),
                   allow_unicode=True)
    os.environ["FACIAL_CONFIG"] = caminho
    cc._cache = None

    import core.face_engine as fe
    fe.FaceEngine = lambda c=None: type("E", (), {"cosine_threshold": 0.5})()
    api = importlib.import_module("api")
    importlib.reload(api)
    from fastapi.testclient import TestClient
    c = TestClient(api.app)

    assert c.get("/health").status_code == 200, "/health não pode exigir token"
    assert c.get("/people").status_code == 401, "rota protegida aceitou sem token"
    assert c.get("/attendance").status_code == 401
    assert c.get("/people", headers={"X-API-Token": "errado"}).status_code == 401
    assert c.get("/people", headers={"X-API-Token": "segredo-de-teste"}).status_code == 200
    assert c.get("/people",
                 headers={"Authorization": "Bearer segredo-de-teste"}).status_code == 200
    return "health aberto; token exigido via X-API-Token e Bearer; token errado = 401"


def _cenario_completo(nome):
    """Pessoa com amostra, evento e trilha — cada um com sua imagem em disco."""
    from core.database import Database
    pasta = os.path.join(TMP, nome)
    snaps = os.path.join(pasta, "snaps")
    tracks = os.path.join(pasta, "tracks")
    os.makedirs(snaps, exist_ok=True)
    os.makedirs(tracks, exist_ok=True)
    db = Database(os.path.join(pasta, "dados.db"))

    def img(base, rel):
        caminho = os.path.join(base, rel)
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        cv2.imwrite(caminho, np.full((40, 40, 3), 128, np.uint8))
        return rel

    pid = db.add_person("Alvo")
    v = np.ones(128, np.float32)
    v /= np.linalg.norm(v)
    db.add_embedding(pid, v, img(snaps, "amostras/1/a.jpg"), 100.0)
    db.add_event(pid, "Alvo", 0.9, img(snaps, "20260820/ev.jpg"), 1)
    tid = db.add_track(time.time(), time.time() + 1, 8,
                       [{"path": img(tracks, "20260820/t.jpg"),
                         "quality": 1.0, "face": "[]"}])
    db.resolve_track(tid, pid, "Alvo", 0.88, "[]")
    return db, pasta, snaps, tracks, pid


@teste
def exclusao_apaga_historico_e_imagens_das_duas_bases():
    """Pedido de exclusão precisa alcançar eventos, trilhas e as duas pastas."""
    db, pasta, snaps, tracks, pid = _cenario_completo("excl")

    assert os.path.exists(os.path.join(snaps, "20260820/ev.jpg"))
    assert os.path.exists(os.path.join(tracks, "20260820/t.jpg"))

    arquivos = db.delete_person(pid)
    assert len(arquivos["snapshots"]) == 2, arquivos      # amostra + evento
    assert len(arquivos["tracks"]) == 1, arquivos

    # o banco não conhece o disco: quem chama apaga. Aqui simulamos a API.
    for rel in arquivos["snapshots"]:
        os.remove(os.path.join(snaps, rel))
    for rel in arquivos["tracks"]:
        os.remove(os.path.join(tracks, rel))

    assert not db.list_people()
    assert db.count_events() == 0, "evento sobreviveu à exclusão"
    assert db.count_tracks_by_status() == {}, "trilha sobreviveu à exclusão"
    assert not os.path.exists(os.path.join(snaps, "20260820/ev.jpg"))
    assert not os.path.exists(os.path.join(tracks, "20260820/t.jpg"))
    return "eventos, trilhas e imagens das duas bases removidos"


@teste
def exclusao_anonimizada_preserva_contagem_sem_identificar():
    from core.database import ANONIMO
    db, pasta, snaps, tracks, pid = _cenario_completo("anon")

    arquivos = db.delete_person(pid, anonimizar=True)
    assert len(arquivos["snapshots"]) == 2 and len(arquivos["tracks"]) == 1

    assert not db.list_people(), "a pessoa deveria sair da lista"
    # as passagens ficam, mas sem identificar quem
    eventos = db.list_events(limit=10)
    assert len(eventos) == 1, eventos
    assert eventos[0]["person_id"] is None and eventos[0]["name"] == ANONIMO
    assert eventos[0]["snapshot_path"] is None, "referência de foto deveria sumir"
    assert eventos[0]["is_known"] == 0
    # a trilha permanece para estatística, sem dono e sem recortes
    assert db.count_tracks_by_status().get("processado") == 1
    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    assert db.attendance(meia, meia + 86400) == [], \
        "anonimizada não pode mais aparecer na chamada"
    return "pessoa sai da chamada; contagem de passagens sobrevive sem identificação"


@teste
def retencao_alcanca_a_pasta_de_trilhas():
    """A limpeza varria só data/snapshots — os recortes ficavam para sempre."""
    import subprocess
    from core.database import Database

    pasta = os.path.join(TMP, "retencao")
    snaps = os.path.join(pasta, "snaps")
    tracks = os.path.join(pasta, "tracks")
    for base in (snaps, tracks):
        for dia in ("20200101", "20991231"):
            d = os.path.join(base, dia)
            os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, "x.jpg"), np.full((40, 40, 3), 90, np.uint8))

    db = Database(os.path.join(pasta, "dados.db"))
    antigo = time.time() - 400 * 86400
    tid = db.add_track(antigo, antigo + 1, 5,
                       [{"path": "20200101/x.jpg", "quality": 1.0, "face": "[]"}])
    db.resolve_track(tid, None, "Desconhecido", 0.2, "[]")

    cfg = yaml.safe_load(open(os.path.join(RAIZ, "config.pi.example.yaml"),
                                    encoding="utf-8"))
    cfg["storage"]["db_path"] = os.path.join(pasta, "dados.db")
    cfg["storage"]["snapshots_dir"] = snaps
    cfg["storage"]["live_path"] = os.path.join(pasta, "live.jpg")
    cfg["tracking"]["crops_dir"] = tracks
    caminho = os.path.join(pasta, "cfg.yaml")
    yaml.safe_dump(cfg, open(caminho, "w", encoding="utf-8"),
                   allow_unicode=True)

    env = dict(os.environ, FACIAL_CONFIG=caminho, PYTHONPATH=RAIZ)
    r = subprocess.run([sys.executable, "scripts/cleanup_snapshots.py",
                        "--days", "30", "--dias-trilhas", "7"],
                       cwd=RAIZ, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr

    assert not os.path.isdir(os.path.join(tracks, "20200101")), \
        f"pasta de trilhas antiga NÃO foi removida:\n{r.stdout}"
    assert not os.path.isdir(os.path.join(snaps, "20200101"))
    assert os.path.isdir(os.path.join(tracks, "20991231")), "removeu dia futuro"
    assert os.path.isdir(os.path.join(snaps, "20991231"))
    assert not db.track_crops(tid), "referência de recorte ficou no banco"
    return "recortes antigos removidos do disco e do banco; dias recentes intactos"


@teste
def retencao_nao_apaga_recortes_de_trilha_pendente():
    """Se o lote parou, apagar recorte pendente jogaria fora dado não usado."""
    import subprocess
    from core.database import Database

    pasta = os.path.join(TMP, "pendente")
    snaps = os.path.join(pasta, "snaps")
    tracks = os.path.join(pasta, "tracks")
    d = os.path.join(tracks, "20200101")
    os.makedirs(d, exist_ok=True)
    os.makedirs(snaps, exist_ok=True)
    cv2.imwrite(os.path.join(d, "x.jpg"), np.full((40, 40, 3), 90, np.uint8))

    db = Database(os.path.join(pasta, "dados.db"))
    antigo = time.time() - 400 * 86400
    db.add_track(antigo, antigo + 1, 5,                   # fica PENDENTE
                 [{"path": "20200101/x.jpg", "quality": 1.0, "face": "[]"}])
    assert db.pending_tracks_before(time.time() - 7 * 86400) == 1

    cfg = yaml.safe_load(open(os.path.join(RAIZ, "config.pi.example.yaml"),
                                    encoding="utf-8"))
    cfg["storage"]["db_path"] = os.path.join(pasta, "dados.db")
    cfg["storage"]["snapshots_dir"] = snaps
    cfg["storage"]["live_path"] = os.path.join(pasta, "live.jpg")
    cfg["tracking"]["crops_dir"] = tracks
    caminho = os.path.join(pasta, "cfg.yaml")
    yaml.safe_dump(cfg, open(caminho, "w", encoding="utf-8"),
                   allow_unicode=True)

    env = dict(os.environ, FACIAL_CONFIG=caminho, PYTHONPATH=RAIZ)
    r = subprocess.run([sys.executable, "scripts/cleanup_snapshots.py",
                        "--dias-trilhas", "7"],
                       cwd=RAIZ, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert os.path.isdir(d), "apagou recorte de trilha PENDENTE"
    assert "PENDENTES" in r.stdout and "facial-batch" in r.stdout, r.stdout
    return "recorte pendente preservado e o motivo explicado na saída"


@teste
def monitor_identifica_o_worker_sem_falso_positivo():
    """Casar a substring 'worker.py' na linha de comando pega o shell errado."""
    from scripts.monitor import _e_o_worker, explicar_throttled

    # o próprio processo de teste NÃO é o worker
    assert not _e_o_worker(os.getpid()), "confundiu o processo de teste com o worker"
    assert not _e_o_worker(1), "PID 1 não pode passar"
    assert not _e_o_worker(999999), "PID inexistente deve dar False"

    # bits do vcgencmd traduzidos
    assert explicar_throttled(0) == []
    agora = explicar_throttled(0x1)
    assert agora and "AGORA" in agora[0], agora
    hist = explicar_throttled(0x50000)
    assert len(hist) == 2 and all("desde o boot" in h or "houve" in h for h in hist), hist
    return "PID do teste, init e inexistente rejeitados; flags traduzidas"


# --------------------------------------------------------------------------- #
# find_camera / calibração — lógica pura
# --------------------------------------------------------------------------- #
@teste
def find_camera_classifica_sem_afirmar_demais():
    from scripts.find_camera import classify, MAC_RE
    assert "TEM RTSP" in classify({"ports": [554, 80], "ip": "x", "mac": ""})
    assert "não respondeu" in classify({"ports": [], "ip": "x", "mac": ""})
    v = classify({"ports": [80], "ip": "x", "mac": ""})
    assert "roteador" in v and "Mibo" not in v, v
    assert MAC_RE.match("98-2a-0a-91-f5-ff") and MAC_RE.match("aa:bb:cc:dd:ee:ff")
    assert not MAC_RE.match("192.168.15.19")
    return "roteador não é chamado de câmera; MAC validado por formato"


def _cenario_calibracao(nome):
    """Detecções nas duas origens, no dia de hoje."""
    from core.database import Database
    pasta = os.path.join(TMP, nome)
    os.makedirs(pasta, exist_ok=True)
    db = Database(os.path.join(pasta, "dados.db"))
    ana = db.add_person("Ana")
    bruno = db.add_person("Bruno")

    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    dia = time.strftime("%Y-%m-%d", time.localtime(meia))
    crop = [{"path": "20260826/c.jpg", "quality": 1.0, "face": "[]"}]

    # Ana pelo modo realtime (events), com dois scores
    for sc in (0.88, 0.71):
        db.add_event(ana, "Ana", sc, "20260826/e.jpg", 1)
    # Bruno pelo modo captura (tracks) — invisível para a versão anterior
    tid = db.add_track(meia + 7.5 * 3600, meia + 7.5 * 3600 + 1, 9, crop)
    db.resolve_track(tid, bruno, "Bruno", 0.41, "[]")
    return db, pasta, dia, ana, bruno


@teste
def calibracao_le_as_duas_origens():
    """A versão anterior lia só `events` e ficava cega no modo captura."""
    from core.database import Database  # noqa: F401
    db, pasta, dia, ana, bruno = _cenario_calibracao("calfonte")

    det = db.list_detections(limit=100)
    fontes = {d["fonte"] for d in det}
    assert fontes == {"evento", "trilha"}, f"faltou uma origem: {fontes}"
    assert len(det) == 3, det
    trilha = next(d for d in det if d["fonte"] == "trilha")
    assert trilha["name"] == "Bruno" and trilha["is_known"] == 1
    assert trilha["snapshot_path"] == "20260826/c.jpg", "recorte não veio"

    # a chave precisa distinguir origens: id repete entre as tabelas
    from scripts.calibrate_threshold import chave
    assert len({chave(d) for d in det}) == 3, "chaves colidiram entre origens"
    return "events + tracks unidos, com recorte e chave sem colisão"


@teste
def calibracao_so_confia_em_chamada_fechada():
    """Chamada aberta sem correção significa 'ninguém olhou', não 'está certo'."""
    from scripts.calibrate_threshold import chave, rotulos_da_chamada
    db, pasta, dia, ana, bruno = _cenario_calibracao("calfech")
    det = db.list_detections(limit=100)

    # chamada AINDA NÃO conferida -> nenhum rótulo derivado
    assert rotulos_da_chamada(db, det) == {}, \
        "tratou chamada aberta como confirmação"

    # marca Bruno como ausente (identificação equivocada) e fecha
    db.set_attendance_override(dia, bruno, False, "não era ele", "Operador")
    db.close_attendance(dia, "Operador", 1, 1)

    labels = rotulos_da_chamada(db, det)
    por_fonte = {chave(d): d for d in det}
    # Ana: conferida e sem correção -> confirmada
    for d in det:
        if d["person_id"] == ana:
            assert labels[chave(d)] == "certo", labels
    # Bruno: marcado ausente -> identificação errada
    trilha = next(d for d in det if d["person_id"] == bruno)
    assert labels[chave(trilha)] == "errado", labels

    # sugestão sai daí, sem ninguém rotular à mão
    import io
    from contextlib import redirect_stdout
    from scripts.calibrate_threshold import juntar_rotulos, sugerir
    combinado, origem = juntar_rotulos(db, det)
    assert origem["chamada"] == 3 and origem["manual"] == 0, origem
    buf = io.StringIO()
    with redirect_stdout(buf):
        sugerir(det, combinado, origem, 0.363)
    saida = buf.getvalue()
    # erro em 0.41, pior acerto em 0.71 -> ponto médio 0.56
    assert "SEPARADAS" in saida and "0.56" in saida, saida
    assert "3 de chamadas conferidas" in saida, saida

    # correção "presente" (falso negativo) não rotula detecção — não houve
    db.reopen_attendance(dia)
    db.set_attendance_override(dia, ana, True, "", "Operador")
    db.close_attendance(dia, "Operador", 2, 2)
    labels2 = rotulos_da_chamada(db, det)
    assert all(labels2[chave(d)] == "certo" or d["person_id"] == bruno
               for d in det if chave(d) in labels2)
    return ("chamada aberta não confirma; fechada rende rótulos automáticos; "
            "ponto médio calculado sem revisão manual")


@teste
def calibracao_nao_inventa_limiar_quando_ha_sobreposicao():
    import io
    from contextlib import redirect_stdout
    from scripts.calibrate_threshold import sugerir

    def det(*scores):
        return [{"fonte": "evento", "id": i + 1, "score": s}
                for i, s in enumerate(scores)]

    def rodar(deteccoes, rotulos):
        origem = {"chamada": len(rotulos), "manual": 0, "total": len(rotulos)}
        buf = io.StringIO()
        with redirect_stdout(buf):
            sugerir(deteccoes, rotulos, origem, 0.363)
        return buf.getvalue()

    # separadas: pior erro 0.42, pior acerto 0.85 -> ponto médio 0.635
    saida = rodar(det(0.42, 0.85, 0.88),
                  {"evento:1": "errado", "evento:2": "certo", "evento:3": "certo"})
    assert "SEPARADAS" in saida and "0.635" in saida, saida

    # sobrepostas: erro 0.80 acima de acertos 0.50 e 0.60 -> não sugere número
    s2 = rodar(det(0.50, 0.80, 0.60),
               {"evento:1": "certo", "evento:2": "errado", "evento:3": "certo"})
    assert "SOBREP" in s2 and "Limiar sugerido" not in s2, s2

    # sem rótulo nenhum: aponta os dois caminhos, não chuta
    s3 = rodar(det(0.5, 0.6), {})
    assert "Sem rótulo nenhum" in s3 and "FECHE chamadas" in s3, s3
    return ("separadas -> 0.635; sobrepostas -> explica sem inventar; "
            "sem rótulo -> orienta a conferir chamadas")


def _banco_recall(nome):
    """Banco com pessoas e um helper para plantar trilhas."""
    from core.database import Database
    pasta = os.path.join(TMP, nome)
    os.makedirs(pasta, exist_ok=True)
    db = Database(os.path.join(pasta, "r.db"))
    ids = {n: db.add_person(n) for n in ("Alfa", "Beta", "Gama", "Delta")}
    crop = [{"path": "c.jpg", "quality": 1.0, "face": "[]"}]

    def trilha(ts, nome_visto, score, status="processado"):
        t = db.add_track(ts, ts + 1, 8, crop)
        pid = ids.get(nome_visto)
        db.resolve_track(t, pid, nome_visto or "Desconhecido", score, "[]",
                         status)
        return t

    return db, ids, trilha


@teste
def recall_classifica_cada_degrau_do_funil():
    """Protocolo espaçado: o horário atribui sozinho, sem ambiguidade."""
    from collections import Counter
    from scripts.measure_recall import atribuir

    db, ids, trilha = _banco_recall("recall_funil")
    base = 1_700_000_000.0
    pessoas = {p["name"].lower(): p["id"] for p in db.list_people()}

    # Uma passagem a cada 60s, cada uma com um desfecho diferente.
    plano = [("Alfa", "acerto"), ("Beta", "desconhecido"), ("Gama", "errada"),
             ("Delta", "sem_recorte"), ("Alfa", "nao_detectada")]
    passagens = []
    for i, (nome, desfecho) in enumerate(plano):
        ts = base + i * 60
        passagens.append({"nome": nome, "ts": ts, "rodada": "sozinho"})
        if desfecho == "acerto":
            trilha(ts + 2, nome, 0.70)
        elif desfecho == "desconhecido":
            trilha(ts + 2, None, 0.30)
        elif desfecho == "errada":
            trilha(ts + 2, "Delta", 0.45)          # Gama identificada como Delta
        elif desfecho == "sem_recorte":
            trilha(ts + 2, None, 0.0, "descartado")
        # nao_detectada: não planta nada

    dets = db.detections_between(base - 30, base + 400)
    sobraram = atribuir(passagens, dets, pessoas, 10.0)
    obtido = Counter(p["resultado"] for p in passagens)

    esperado = {"acerto": 1, "desconhecido": 1, "errada": 1,
                "sem_recorte": 1, "nao_detectada": 1}
    assert dict(obtido) == esperado, f"{dict(obtido)} != {esperado}"
    assert sobraram == 0, f"sobraram {sobraram} detecções"
    assert not any(p["ambiguo"] for p in passagens), "não devia haver ambíguo"

    errada = next(p for p in passagens if p["resultado"] == "errada")
    assert errada["nome"] == "Gama" and errada["visto"] == "Delta", errada
    return "5 degraus reconhecidos; nada sobrando; nenhuma ambiguidade"


@teste
def recall_nao_inventa_erro_com_passagens_vizinhas():
    """O bug que o teste pegou: vizinha próxima virava 'pessoa errada'.

    Alfa e Beta atravessam com 2s de diferença e AMBOS são identificados
    certo. Classificando isolado, a detecção da Alfa cai na janela do Beta e
    é contada como 'Beta identificado como Alfa' — erro inventado.
    """
    from collections import Counter
    from scripts.measure_recall import atribuir

    db, ids, trilha = _banco_recall("recall_vizinha")
    base = 1_700_100_000.0
    pessoas = {p["name"].lower(): p["id"] for p in db.list_people()}

    passagens = [{"nome": "Alfa", "ts": base, "rodada": "grupo"},
                 {"nome": "Beta", "ts": base + 2, "rodada": "grupo"}]
    trilha(base + 1, "Alfa", 0.71)
    trilha(base + 3, "Beta", 0.69)

    dets = db.detections_between(base - 30, base + 60)
    atribuir(passagens, dets, pessoas, 10.0)
    obtido = Counter(p["resultado"] for p in passagens)

    assert obtido["acerto"] == 2, f"esperava 2 acertos, veio {dict(obtido)}"
    assert obtido["errada"] == 0, "inventou erro com vizinha na janela"
    return "duas passagens a 2s, ambas certas, zero erro inventado"


@teste
def recall_marca_ambiguidade_em_travessia_simultanea():
    """Horário idêntico não decide de quem é o rosto — e o script diz isso."""
    import io
    from contextlib import redirect_stdout
    from scripts.measure_recall import atribuir, _relatorio_funil

    db, ids, trilha = _banco_recall("recall_ambiguo")
    base = 1_700_200_000.0
    pessoas = {p["name"].lower(): p["id"] for p in db.list_people()}

    # Três pessoas atravessam JUNTAS; sai uma detecção nomeando a Alfa.
    passagens = [{"nome": n, "ts": base, "rodada": "grupo"}
                 for n in ("Alfa", "Beta", "Gama")]
    trilha(base + 1, "Alfa", 0.70)

    dets = db.detections_between(base - 30, base + 60)
    atribuir(passagens, dets, pessoas, 10.0)

    acerto = next(p for p in passagens if p["resultado"] == "acerto")
    assert acerto["ambiguo"], "devia marcar ambíguo: horários empatados"

    buf = io.StringIO()
    with redirect_stdout(buf):
        _relatorio_funil(passagens, 0.363)
    saida = buf.getvalue()
    assert "não é" in saida and "mensurável" in saida, saida
    assert "UM POR VEZ" in saida, "devia indicar a rodada espaçada"
    return "empate de horário marca ambíguo e o relatório recusa o número"


@teste
def recall_da_chamada_conta_falso_negativo():
    """Presente marcado à mão sem detecção nenhuma = o sistema perdeu."""
    import io
    from contextlib import redirect_stdout
    from scripts.measure_recall import medir_chamada

    db, ids, trilha = _banco_recall("recall_chamada")
    hoje = time.strftime("%Y-%m-%d")
    base = time.mktime(time.strptime(f"{hoje} 07:30:00", "%Y-%m-%d %H:%M:%S"))

    for i, n in enumerate(("Alfa", "Beta")):          # sistema pegou 2
        trilha(base + i * 20, n, 0.70)
    # conferência: Delta estava lá e o sistema não pegou
    db.set_attendance_override(hoje, ids["Delta"], True, "vi entrar", "Alfa")
    db.close_attendance(hoje, "Alfa", 3, 1)

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = medir_chamada(db)
    saida = buf.getvalue()

    assert rc == 0, saida
    assert "2 de 3" in saida, saida            # 2 identificados de 3 presentes
    assert "Delta" in saida, "devia nomear quem foi perdido"
    assert "66.7%" in saida, saida

    # dia aberto não conta: reabre e a medição não deve mais achar nada
    db.reopen_attendance(hoje)
    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        rc2 = medir_chamada(db)
    assert rc2 == 1 and "Nenhuma chamada fechada" in buf2.getvalue()
    return "recall 2/3 com Delta nomeado; chamada reaberta deixa de contar"


@teste
def auth_libera_local_e_recusa_remoto_sem_token():
    """A regra por exposição: local passa, rede sem token é RECUSADA."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    # mesma máquina, nenhum token no config -> tudo liberado
    c, _ = _api_cliente("auth_local", host="127.0.0.1")
    assert c.get("/health").status_code == 200
    assert c.get("/people").status_code == 200, "local não devia exigir token"
    assert c.get("/docs").status_code == 200, "/docs local devia abrir"

    import importlib
    api = importlib.import_module("api")
    # As formas de endereço local que uma lista fixa deixaria de fora.
    # ::ffff:127.0.0.1 é conexão IPv4 chegando por socket IPv6 (dual-stack);
    # 127.0.0.2 porque o loopback é o /8 inteiro, não só o .1.
    for local in ("127.0.0.1", "::1", "127.0.0.2", "::ffff:127.0.0.1",
                  "127.255.255.254"):
        assert api.endereco_local(local), f"{local} devia contar como local"
    for remoto in ("10.0.0.9", "192.168.1.7", "0.0.0.0", "", "testclient",
                   "::ffff:10.0.0.9"):
        assert not api.endereco_local(remoto), f"{remoto} NÃO devia ser local"

    # pela rede, nenhum token configurado -> 503 (antes isto era 200 aberto)
    c2, _ = _api_cliente("auth_remoto_sem", host="10.0.0.9")
    assert c2.get("/health").status_code == 200, "/health fica aberta"
    r = c2.get("/people")
    assert r.status_code == 503, f"esperava 503, veio {r.status_code}"
    assert "token" in r.json()["detail"].lower(), r.json()
    assert "secrets.token_urlsafe" in r.json()["detail"], "devia ensinar a gerar"

    # a forma IPv6-mapeada precisa passar como local, senão o teste local
    # numa máquina em dual-stack tomaria 503
    c3, _ = _api_cliente("auth_v6", host="::ffff:127.0.0.1")
    assert c3.get("/people").status_code == 200, "IPv4 via socket IPv6 travou"
    return ("local sem token: 200 (inclui ::ffff:127.0.0.1) | "
            "rede sem token: 503 com instrução")


@teste
def auth_valida_token_e_protege_o_docs():
    """Token certo passa, errado não, e /docs deixa de vazar o mapa da API."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, _ = _api_cliente("auth_token", host="10.0.0.9", **{"api.token": "s3gr3d0"})

    assert c.get("/people").status_code == 401, "sem cabeçalho devia dar 401"
    assert c.get("/people", headers={"x-api-token": "errado"}).status_code == 401
    assert c.get("/people", headers={"x-api-token": "s3gr3d0"}).status_code == 200
    # Bearer é a forma que o sistema da escola provavelmente vai usar
    assert c.get("/people",
                 headers={"authorization": "Bearer s3gr3d0"}).status_code == 200

    # /docs, /openapi.json e /redoc: registradas no nível do Starlette, não
    # executam dependências do router. Com `dependencies=[Depends(...)]` no app
    # elas respondiam 200 para cliente remoto sem token — o middleware corrige.
    for rota in ("/docs", "/openapi.json", "/redoc"):
        assert c.get(rota).status_code == 401, f"{rota} vazou sem token"
        assert c.get(rota, headers={"x-api-token": "s3gr3d0"}).status_code == 200

    return "401 sem/com token errado; 200 via header e Bearer; /docs protegido"


@teste
def auth_tokens_por_consumidor_e_compatibilidade():
    """Mapa nome->token funciona, identifica quem chamou, e revoga em separado."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    api = importlib.import_module("api")

    # forma nova
    assert api._carregar_tokens({"tokens": {"painel": "a", "escola": "b"}}) == \
        {"painel": "a", "escola": "b"}
    # forma antiga continua valendo
    assert api._carregar_tokens({"token": "x"}) == {"padrao": "x"}
    # as duas juntas
    assert api._carregar_tokens({"token": "x", "tokens": {"escola": "b"}}) == \
        {"padrao": "x", "escola": "b"}
    # vazio e lixo são ignorados, não viram token válido
    assert api._carregar_tokens({"token": "  ", "tokens": {"a": "", "b": None}}) == {}
    assert api._carregar_tokens(None) == {}

    c, _ = _api_cliente("auth_multi", host="10.0.0.9",
                        **{"api.token": "", "api.tokens": {"painel": "p1",
                                                           "escola": "e1"}})
    assert c.get("/people", headers={"x-api-token": "p1"}).status_code == 200
    assert c.get("/people", headers={"x-api-token": "e1"}).status_code == 200
    assert c.get("/people", headers={"x-api-token": "p2"}).status_code == 401
    return "mapa e string convivem; vazio não vira token; dois consumidores ok"


@teste
def auth_snapshot_nao_escapa_da_pasta():
    """Path traversal e o irmão de nome parecido que o startswith deixava passar."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, pasta = _api_cliente("auth_path", host="127.0.0.1")
    import importlib
    api = importlib.import_module("api")

    # arquivo legítimo dentro da base
    base = api.SNAP_BASE
    base.mkdir(parents=True, exist_ok=True)
    (base / "ok.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    assert c.get("/snapshots/ok.jpg").status_code == 200

    # o ataque óbvio, já barrado pelo .resolve()
    assert c.get("/snapshots/../../../etc/passwd").status_code in (404, 200)
    assert c.get("/snapshots/..%2f..%2fetc%2fpasswd").status_code == 404

    # o caso que o startswith deixava passar: diretório IRMÃO de nome parecido
    irmao = base.parent / (base.name + "-privado")
    irmao.mkdir(parents=True, exist_ok=True)
    (irmao / "sigilo.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    alvo = f"/snapshots/../{base.name}-privado/sigilo.jpg"
    r = c.get(alvo)
    assert r.status_code == 404, \
        f"vazou arquivo de diretório irmão ({r.status_code}) — is_relative_to falhou"
    return "arquivo válido serve; traversal e diretório irmão barrados"


@teste
def interface_web_so_chama_rotas_que_existem():
    """Todo caminho e método que o JS usa tem que existir na API.

    Guarda contra a falha mais chata desse tipo de interface: um caminho
    digitado errado, ou um POST numa rota que só aceita GET. Nada disso quebra
    o import nem aparece em teste de Python — quebra no navegador, na hora do
    clique, e o sintoma é um botão que não faz nada.
    """
    import ast
    import re
    from collections import defaultdict

    js = os.path.join(RAIZ, "web", "app.js")
    if not os.path.exists(js):
        return "PULADO: interface web ainda não existe"

    # Lê os decoradores do FONTE, sem importar o módulo. Importar `api` abre o
    # banco e carrega os modelos, então o teste passava a depender do config
    # do ambiente — e falhou com "disk I/O error" ao topar com o banco da
    # instalação em uso. Análise estática não precisa de nada disso.
    arvore = ast.parse(open(os.path.join(RAIZ, "api.py"), encoding="utf-8").read())
    rotas = defaultdict(set)
    for no in ast.walk(arvore):
        if not isinstance(no, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in no.decorator_list:
            # @app.get("/x") / @app.post("/x") ...
            if (isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and isinstance(dec.func.value, ast.Name)
                    and dec.func.value.id == "app"
                    and dec.func.attr in ("get", "post", "put", "patch", "delete")
                    and dec.args
                    and isinstance(dec.args[0], ast.Constant)):
                rotas[dec.args[0].value].add(dec.func.attr.upper())
    assert rotas, "não extraí rota nenhuma do api.py — o padrão mudou?"

    fonte = open(js, encoding="utf-8").read()

    def limpar(s):
        # `${dia}` e afins viram um segmento qualquer; a query não entra
        return re.sub(r"\$\{[^}]+\}", "X", s).split("?")[0]

    def casa(caminho):
        if caminho in rotas:
            return caminho
        for r in rotas:
            p = re.sub(r"\{[^}]+:path\}", ".*", r)
            p = re.sub(r"\{[^}]+\}", "[^/]+", p)
            if re.fullmatch(p, caminho):
                return r
        return None

    usos = set()
    for m in re.finditer(r'api\(\s*([`"])((?:(?!\1).)*)\1\s*(?:,\s*\{([^}]*))?',
                         fonte):
        met = (re.search(r'metodo:\s*"(\w+)"', m.group(3) or "")
               or [None, "GET"])[1]
        usos.add((limpar(m.group(2)), met))
    for m in re.finditer(r'fetch\(\s*"([^"?]+)', fonte):
        usos.add((m.group(1), "GET"))

    assert usos, "não extraí nenhuma chamada do app.js — regex desatualizada?"

    problemas = []
    for caminho, metodo in sorted(usos):
        r = casa(caminho)
        if r is None:
            problemas.append(f"{metodo} {caminho}: rota inexistente")
        elif metodo not in rotas[r]:
            problemas.append(f"{metodo} {caminho}: {r} aceita "
                             f"{sorted(rotas[r])}")
    assert not problemas, "\n".join(problemas)
    return f"{len(usos)} par(es) caminho/método do JS conferem com a API"


@teste
def sessao_por_cookie_autentica_a_interface_web():
    """A interface web autentica por cookie HttpOnly, não guardando o token.

    Em localStorage qualquer script da página leria o valor. HttpOnly o torna
    invisível para JavaScript, então o token existe só no tráfego.
    """
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, _ = _api_cliente("sessao", host="10.0.0.9", **{"api.token": "s3gr3d0"})

    # /session tem que responder SEM autenticação — é a rota que autentica, e
    # exigir sessão nela impediria qualquer login.
    s = c.get("/session")
    assert s.status_code == 200, s.text
    assert s.json() == {"autenticado": False, "consumidor": None,
                        "token_exigido": True, "motivo": None}, s.json()

    # Os estáticos ficam abertos, senão a própria tela de login não carrega.
    # Não contêm dado de ninguém — só o código da tela.
    assert c.get("/painel/").status_code in (200, 404), "estáticos não podem dar 401"

    # Sem sessão, rota de dados continua barrada.
    assert c.get("/attendance").status_code == 401

    # Token errado não abre sessão.
    assert c.post("/session", json={"token": "errado"}).status_code == 401
    assert c.get("/attendance").status_code == 401

    # Token certo abre, e o cookie é HttpOnly.
    r = c.post("/session", json={"token": "s3gr3d0"})
    assert r.status_code == 200 and r.json()["consumidor"] == "padrao", r.text
    set_cookie = r.headers.get("set-cookie", "")
    assert "httponly" in set_cookie.lower(), f"cookie sem HttpOnly: {set_cookie}"
    assert "samesite=strict" in set_cookie.lower().replace(" ", ""), set_cookie

    # Agora o cookie (que o cliente guardou) autentica sozinho.
    assert c.get("/attendance").status_code == 200
    assert c.get("/session").json()["autenticado"] is True

    # O cabeçalho continua valendo: é como o sistema da escola vai chamar.
    c2, _ = _api_cliente("sessao2", host="10.0.0.9", **{"api.token": "s3gr3d0"})
    assert c2.get("/attendance",
                  headers={"x-api-token": "s3gr3d0"}).status_code == 200

    # Sair encerra a sessão.
    c.request("DELETE", "/session")
    assert c.get("/attendance").status_code == 401

    # Cliente LOCAL não precisa de nada disso.
    c3, _ = _api_cliente("sessao3", host="127.0.0.1", **{"api.token": "s3gr3d0"})
    assert c3.get("/session").json()["autenticado"] is True
    assert c3.get("/attendance").status_code == 200
    return ("cookie HttpOnly e SameSite=Strict; /session aberta; estáticos "
            "abertos; header preservado para a escola; local dispensa")


@teste
def rotulos_ficam_no_banco_e_nao_mexem_na_presenca():
    """Uma fonte só para 'certo/errado', e rotular não altera a chamada."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    c, pasta = _api_cliente("rotulos", host="127.0.0.1")
    api = importlib.import_module("api")
    db = api.db

    hoje = time.strftime("%Y-%m-%d")
    alfa = db.add_person("Alfa")
    e1 = db.add_event(alfa, "Alfa", 0.91, "20260101/a.jpg", 1)
    e2 = db.add_event(alfa, "Alfa", 0.42, "20260101/b.jpg", 1)

    # --- filtro por pessoa e união das duas origens ------------------------- #
    beta = db.add_person("Beta")
    t = db.add_track(time.time(), time.time() + 1, 8,
                     [{"path": "20260101/c.jpg", "quality": 9.0, "face": "[]"}])
    db.resolve_track(t, beta, "Beta", 0.80, "[]")

    todas = c.get("/detections").json()["deteccoes"]
    assert {d["fonte"] for d in todas} == {"evento", "trilha"}, \
        "a lista tem que unir os dois modos, senão fica vazia em captura"

    so_alfa = c.get("/detections", params={"person_id": alfa}).json()["deteccoes"]
    assert {d["nome"] for d in so_alfa} == {"Alfa"}, so_alfa
    assert len(so_alfa) == 2, so_alfa

    # URLs na base certa de cada origem
    ev = next(d for d in todas if d["fonte"] == "evento")
    tr = next(d for d in todas if d["fonte"] == "trilha")
    assert ev["foto_url"].startswith("/snapshots/"), ev
    assert tr["foto_url"].startswith("/tracks/"), tr

    # --- rotular NÃO pode mexer na presença --------------------------------- #
    antes = c.get("/attendance", params={"dia": hoje}).json()
    presentes_antes = {p["nome"] for p in antes["presentes"]}
    assert "Alfa" in presentes_antes

    r = c.post("/detections/label",
               json={"fonte": "evento", "detection_id": e2,
                     "rotulo": "errado", "autor": "Operador"})
    assert r.status_code == 200, r.text

    depois = c.get("/attendance", params={"dia": hoje}).json()
    assert {p["nome"] for p in depois["presentes"]} == presentes_antes, \
        "rotular detecção não pode alterar a chamada"
    assert depois["correcoes"]["total"] == antes["correcoes"]["total"], \
        "rótulo não é correção de chamada"

    # Marcada como errada SEM dizer de quem é, a detecção sai da lista da
    # pessoa e vai para o balde dos sem identidade. (Antes ela permanecia na
    # lista, só com uma marca — e a revisão nunca convergia.)
    lista = c.get("/detections", params={"person_id": alfa}).json()["deteccoes"]
    ids_alfa = {d["id"] for d in lista if d["fonte"] == "evento"}
    assert ids_alfa == {e1}, f"a marcada devia ter saído: {ids_alfa}"
    assert all(d["rotulo"] is None for d in lista), lista

    sem_id = c.get("/detections", params={"person_id": -1}).json()["deteccoes"]
    marcada = next(d for d in sem_id
                   if d["fonte"] == "evento" and d["id"] == e2)
    assert marcada["rotulo"] == "errado", marcada

    # desfazer devolve para quem o sistema tinha dito
    c.request("DELETE", "/detections/label",
              params={"fonte": "evento", "detection_id": e2})
    lista = c.get("/detections", params={"person_id": alfa}).json()["deteccoes"]
    assert {d["id"] for d in lista if d["fonte"] == "evento"} == {e1, e2}
    assert all(d["rotulo"] is None for d in lista), lista

    # valor inválido é recusado, não gravado torto
    assert c.post("/detections/label",
                  json={"fonte": "evento", "detection_id": e1,
                        "rotulo": "talvez"}).status_code == 400

    # --- a calibração lê do banco, e o manual vence o derivado -------------- #
    from scripts.calibrate_threshold import juntar_rotulos
    db.set_detection_label("evento", e1, "errado", "painel")
    db.set_attendance_override(hoje, alfa, True, "", "Operador")
    db.close_attendance(hoje, "Operador", 2, 1)

    deteccoes = db.list_detections(limit=100)
    combinado, origem = juntar_rotulos(db, deteccoes)
    assert combinado[f"evento:{e1}"] == "errado", \
        "o rótulo do painel tem que prevalecer sobre o derivado da chamada"
    assert origem["manual"] >= 1, origem
    return ("duas origens numa lista só; filtro por pessoa; rótulo no banco "
            "sem tocar na presença; manual vence o derivado")


@teste
def miniatura_encolhe_sem_regerar_e_sem_vazar():
    """Lista pede miniatura; a lupa continua com a original."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    from core.imagem import LARGURAS_MINIATURA, caminho_miniatura, escrever

    c, _ = _api_cliente("miniatura", host="127.0.0.1")
    api = importlib.import_module("api")

    base = api.SNAP_BASE / "20260925"
    base.mkdir(parents=True, exist_ok=True)
    grande = np.zeros((480, 640, 3), np.uint8)
    grande[:, :, 1] = np.tile(np.arange(640, dtype=np.uint8), (480, 1))
    assert escrever(base / "f.jpg", grande)
    original = (base / "f.jpg").stat().st_size

    # --- a miniatura é menor e tem as dimensões pedidas -------------------- #
    r = c.get("/snapshots/20260925/f.jpg?largura=128")
    assert r.status_code == 200, r.text
    assert len(r.content) < original / 5, (len(r.content), original)
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 128, img.shape
    assert img.shape[0] == 96, "proporção 4:3 tem que ser preservada"

    # --- gera UMA vez: o Pi não pode redimensionar a cada carregamento ----- #
    mini = caminho_miniatura(base / "f.jpg", 128)
    assert mini.exists(), "devia ter guardado em disco"
    marca = mini.stat().st_mtime_ns
    time.sleep(0.01)
    c.get("/snapshots/20260925/f.jpg?largura=128")
    assert mini.stat().st_mtime_ns == marca, "regerou em vez de reusar o cache"

    # --- a original continua intacta e é o que a lupa recebe --------------- #
    r_orig = c.get("/snapshots/20260925/f.jpg")
    assert len(r_orig.content) == original, "a original não pode ser alterada"
    assert (base / "f.jpg").stat().st_size == original

    # --- largura fora da lista é recusada, não gera arquivo ---------------- #
    assert c.get("/snapshots/20260925/f.jpg?largura=999").status_code == 400
    sobras = [p for p in base.iterdir() if "999" in p.name]
    assert not sobras, f"largura livre encheria o cartão: {sobras}"
    assert set(LARGURAS_MINIATURA) == {128, 320}, LARGURAS_MINIATURA

    # --- miniatura de miniatura não acumula lixo --------------------------- #
    r = c.get(f"/snapshots/20260925/{mini.name}?largura=320")
    assert r.status_code == 200, r.text
    assert not caminho_miniatura(mini, 320).exists(), "gerou mini da mini"

    # --- a proteção de caminho continua valendo COM largura ---------------- #
    assert c.get("/snapshots/../../etc/passwd?largura=128").status_code == 404

    # --- a retenção alcança: fica na pasta do dia -------------------------- #
    assert mini.parent == base, "miniatura fora da pasta do dia escaparia da retenção"

    # --- cache do navegador, senão a primeira carga se repete sempre ------- #
    assert "max-age" in r_orig.headers.get("cache-control", ""), r_orig.headers
    return ("128px com 4:3 preservado; cache em disco reusado; original "
            "intacta; largura livre recusada; traversal barrado")


@teste
def cadastro_avisa_quando_ha_mais_de_um_rosto():
    """Com duas pessoas em cena, a captura pega a ERRADA sem avisar.

    O preview desenhava todos os rostos iguais, e a captura usa `best_face` —
    o maior do quadro, normalmente quem está mais perto da câmera, que é quem
    está operando o computador, não quem está sendo cadastrado. O resultado
    real: uma galeria inteira com o rosto de outra pessoa, descoberta semanas
    depois como 75 confusões do mesmo par.
    """
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    c, pasta = _api_cliente("dois_rostos", host="127.0.0.1")
    api = importlib.import_module("api")

    # Engine com DOIS rostos: um grande (perto) e um pequeno (a pessoa certa)
    grande = face_em(300, 200, 160)
    pequeno = face_em(60, 80, 70)

    class DoisRostos:
        cosine_threshold = 0.5

        def __init__(self, cfg=None):
            pass

        def detect(self, img):
            return [pequeno, grande]

        @staticmethod
        def best_face(fs):
            return max(fs, key=lambda f: float(f[2]) * float(f[3])) if fs else None

        def embed(self, img, f):
            v = np.zeros(128, np.float32)
            v[0] = 1.0
            return v

        def match(self, v, m, ids):
            return None, 0.0

    api.engine = DoisRostos()

    sid = c.post("/enroll/start", json={"name": "Lais"}).json()["session_id"]
    r = c.post("/enroll/capture", json={"session_id": sid}).json()
    assert r["ok"], r
    assert r.get("aviso"), "captura com 2 rostos tem que avisar"
    assert "MAIOR" in r["aviso"], r["aviso"]

    # O preview marca qual será capturado, em vez de desenhar todos iguais
    resp = c.get("/enroll/preview")
    assert resp.status_code == 200, resp.text
    assert resp.headers.get("X-Rostos") == "2", resp.headers

    # Com um rosto só, nada de aviso — senão vira ruído que ninguém lê
    class UmRosto(DoisRostos):
        def detect(self, img):
            return [grande]

    api.engine = UmRosto()
    r2 = c.post("/enroll/capture", json={"session_id": sid}).json()
    assert r2["ok"] and not r2.get("aviso"), r2
    assert c.get("/enroll/preview").headers.get("X-Rostos") == "1"
    return ("captura com 2 rostos avisa que pegou o maior; preview conta os "
            "rostos; com 1 rosto não há ruído")


@teste
def calibracao_nao_perde_rotulo_fora_da_janela():
    """Rótulo antigo não pode sumir porque o worker gerou eventos depois.

    O relatório analisa as N detecções mais recentes — certo para o
    histograma. Mas o limiar depende dos RÓTULOS, e cada rótulo é alguém que
    olhou uma foto e decidiu. Marcar 30 erros e depois deixar o worker rodando
    fazia as marcações saírem da janela e serem ignoradas EM SILÊNCIO: o
    relatório dizia "30 manuais" e usava zero, resultando em "0 erros" e
    nenhuma sugestão possível.
    """
    import io
    from contextlib import redirect_stdout
    from scripts.calibrate_threshold import (incluir_rotuladas, juntar_rotulos,
                                             sugerir)

    db, ids, trilha = _banco_recall("janela")
    alfa, beta = ids["Alfa"], ids["Beta"]
    hoje = time.strftime("%Y-%m-%d")
    base = time.mktime(time.strptime(f"{hoje} 06:00:00", "%Y-%m-%d %H:%M:%S"))

    antigos = []
    for i in range(5):
        eid = db.add_event(alfa, "Alfa", 0.40 + i * 0.01, f"v{i}.jpg", 1,
                           ts=base + i)
        db.set_detection_label("evento", eid, "errado", "Operador",
                               pessoa_correta=beta)
        antigos.append(eid)
    for i in range(40):
        db.add_event(alfa, "Alfa", 0.75, f"n{i}.jpg", 1, ts=base + 3600 + i)
    db.close_attendance(hoje, "Operador", 1, 0)

    # A janela estreita (20) deixa os 5 antigos de fora, como no caso real.
    janela = db.list_detections(limit=20)
    assert not ({f"evento:{e}" for e in antigos}
                & {f"evento:{d['id']}" for d in janela
                   if d["fonte"] == "evento"}), "cenário inválido"

    buf = io.StringIO()
    with redirect_stdout(buf):
        completo = incluir_rotuladas(db, janela)
    assert len(completo) == len(janela) + 5, len(completo)
    assert "fora da janela" in buf.getvalue(), buf.getvalue()

    labels, origem = juntar_rotulos(db, completo)
    assert origem["manual"] == 5, origem
    assert origem["orfaos"] == 0, origem

    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        sugerir(completo, labels, origem, 0.363)
    saida = buf2.getvalue()
    assert "erros: 5" in saida, saida
    assert "SEPARADAS" in saida, saida

    # Sem a inclusão, o mesmo cenário produzia zero erro e nenhuma sugestão —
    # exatamente a saída confusa que motivou a correção.
    labels_curto, origem_curto = juntar_rotulos(db, janela)
    buf3 = io.StringIO()
    with redirect_stdout(buf3):
        sugerir(janela, labels_curto, origem_curto, 0.363)
    assert "erros: 0" in buf3.getvalue()
    # e a contagem não pode mais MENTIR dizendo que há manuais em uso
    assert origem_curto["manual"] == 0, origem_curto
    assert origem_curto["orfaos"] == 5, origem_curto
    return ("rótulo fora da janela é recuperado; contagem de 'manuais' passa "
            "a refletir só o que entra no cálculo")


@teste
def calibracao_mostra_cobertura_e_confusoes():
    """Responde 'minhas marcações adiantaram?' — cobertura, margem e pares."""
    import io
    from contextlib import redirect_stdout
    from scripts.calibrate_threshold import cobertura, sugerir

    db, ids, trilha = _banco_recall("cobertura")
    # 6 detecções: 3 conferidas certas, 2 corrigidas para outra pessoa,
    # 1 marcada errada sem dizer de quem é.
    det, labels = [], {}
    for i, s in enumerate((0.80, 0.78, 0.76)):
        det.append({"fonte": "evento", "id": i + 1, "score": s, "name": "Alfa"})
        labels[f"evento:{i + 1}"] = "certo"
    for i, (s, alvo) in enumerate(((0.44, ids["Beta"]), (0.41, ids["Beta"]),
                                   (0.39, None)), start=4):
        det.append({"fonte": "evento", "id": i, "score": s, "name": "Alfa"})
        labels[f"evento:{i}"] = "errado"
        db.set_detection_label("evento", i, "errado", "Operador",
                               pessoa_correta=alvo)

    origem = {"chamada": 3, "manual": 3, "total": 6}
    buf = io.StringIO()
    with redirect_stdout(buf):
        cobertura(db, det, labels, origem)
        sugerir(det, labels, origem, 0.363)
    saida = buf.getvalue()

    assert "6 de 6 detecções conferidas (100%)" in saida, saida
    assert "3 acerto(s), 3 erro(s)" in saida, saida
    # O par confundido é a informação mais acionável: aponta quem recadastrar
    assert "Alfa -> Beta: 2x" in saida, saida
    assert "1 erro(s) sem dizer de quem era" in saida, saida
    # Margem: 0.76 - 0.44 = 0.32
    assert "Margem: 0.320" in saida, saida
    assert "0.6" in saida, "ponto médio entre 0.44 e 0.76"

    # Sem correção de identidade, não inventa par de confusão
    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        cobertura(db, det[:3], {k: labels[k] for k in list(labels)[:3]},
                  {"chamada": 3, "manual": 0, "total": 3})
    assert "Confusões identificadas" not in buf2.getvalue(), buf2.getvalue()
    return ("cobertura em %, veredito, pares confundidos, erros sem alvo "
            "e margem entre as distribuições")


@teste
def correcao_move_a_deteccao_para_a_pessoa_certa():
    """Marcar 'não é ela, é a fulana' tira da lista de uma e põe na da outra.

    Sem isso, marcar erro não limpava nada: o rosto errado continuava
    aparecendo sob o nome errado e a revisão nunca convergia.
    """
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    c, _ = _api_cliente("correcao", host="127.0.0.1")
    api = importlib.import_module("api")
    db = api.db

    alfa = db.add_person("Alfa")
    beta = db.add_person("Beta")
    e1 = db.add_event(alfa, "Alfa", 0.90, "20260101/a.jpg", 1)
    e2 = db.add_event(alfa, "Alfa", 0.41, "20260101/b.jpg", 1)   # na verdade Beta
    e3 = db.add_event(alfa, "Alfa", 0.38, "20260101/c.jpg", 1)   # nem é aluno
    db.add_event(None, "Desconhecido", 0.20, "20260101/d.jpg", 0)

    def ids(person_id):
        r = c.get("/detections", params={"person_id": person_id}).json()
        return {d["id"] for d in r["deteccoes"] if d["fonte"] == "evento"}

    assert ids(alfa) == {e1, e2, e3}, ids(alfa)
    assert ids(beta) == set()

    # "não é a Alfa, é a Beta"
    r = c.post("/detections/label", json={
        "fonte": "evento", "detection_id": e2, "rotulo": "errado",
        "pessoa_correta": beta, "autor": "Operador"})
    assert r.status_code == 200, r.text

    # "não é a Alfa, e não é ninguém cadastrado" (-1; null é "não informado")
    c.post("/detections/label", json={
        "fonte": "evento", "detection_id": e3, "rotulo": "errado",
        "pessoa_correta": -1})

    assert ids(alfa) == {e1}, "a corrigida tinha que sair da lista da Alfa"
    assert ids(beta) == {e2}, "e entrar na da Beta"

    # O balde de desconhecidos junta os não reconhecidos e os marcados como
    # não cadastrados — é onde se procura quem passou e o sistema não conhece.
    desc = c.get("/detections", params={"person_id": -1}).json()["deteccoes"]
    assert e3 in {d["id"] for d in desc}, "marcado 'não cadastrado' devia ir p/ lá"
    assert any(not d["is_known"] for d in desc), "e os não reconhecidos também"
    assert e1 not in {d["id"] for d in desc}

    # A correção viaja no payload, para a tela poder mostrar
    d2 = next(d for d in c.get("/detections").json()["deteccoes"]
              if d["id"] == e2 and d["fonte"] == "evento")
    assert d2["rotulo"] == "errado" and d2["efetivo_nome"] == "Beta", d2

    # Pessoa inexistente é recusada, não gravada torta
    assert c.post("/detections/label", json={
        "fonte": "evento", "detection_id": e1, "rotulo": "errado",
        "pessoa_correta": 99999}).status_code == 400

    # 'certo' não carrega alvo: estado contraditório esperando para confundir
    db.set_detection_label("evento", e1, "certo", "x", pessoa_correta=beta)
    with db._connect() as con:
        alvo = con.execute("SELECT pessoa_correta FROM detection_labels "
                           "WHERE fonte='evento' AND detection_id=?",
                           (e1,)).fetchone()[0]
    assert alvo is None, "acerto não pode guardar 'pessoa correta'"

    # Desfazer devolve a detecção para quem o sistema disse
    c.request("DELETE", "/detections/label",
              params={"fonte": "evento", "detection_id": e2})
    assert ids(alfa) == {e1, e2}, "desfazer devia trazer de volta"
    return ("corrigida muda de lista; balde de desconhecidos; alvo inválido "
            "recusado; acerto não guarda alvo; desfazer reverte")


@teste
def chamada_ignora_foto_marcada_como_errada():
    """A 'melhor captura' não pode ser uma foto que alguém disse não ser dela."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    c, _ = _api_cliente("foto_errada", host="127.0.0.1")
    api = importlib.import_module("api")
    db = api.db

    hoje = time.strftime("%Y-%m-%d")
    alfa = db.add_person("Alfa")
    alta = db.add_event(alfa, "Alfa", 0.95, "20260101/alta.jpg", 1)
    db.add_event(alfa, "Alfa", 0.60, "20260101/media.jpg", 1)

    d = c.get("/attendance", params={"dia": hoje}).json()
    p = next(x for x in d["presentes"] if x["nome"] == "Alfa")
    assert p["foto_url"].endswith("alta.jpg"), p

    # A de maior score era de outra pessoa: a foto tem que passar para a
    # próxima, senão a chamada contradiz a própria conferência.
    c.post("/detections/label", json={"fonte": "evento", "detection_id": alta,
                                      "rotulo": "errado"})
    d = c.get("/attendance", params={"dia": hoje}).json()
    p = next(x for x in d["presentes"] if x["nome"] == "Alfa")
    assert p["foto_url"].endswith("media.jpg"), p
    return "foto marcada como errada deixa de ser a melhor captura do dia"


@teste
def rotulos_migram_do_json_antigo():
    """O JSON que o calibrate usava vira linha no banco, uma vez só."""
    import json as _json
    from pathlib import Path
    from core.database import Database
    import scripts.calibrate_threshold as cal

    pasta = os.path.join(TMP, "migra")
    os.makedirs(pasta, exist_ok=True)
    db = Database(os.path.join(pasta, "m.db"))

    # Aponta LABELS_FILE para o temporário. A primeira versão deste teste
    # salvava e restaurava o arquivo REAL em data/ — mexer no dado do projeto
    # para testar é pedir para perder dado, e ainda quebrou por permissão de
    # rename no diretório montado. `project_path` respeita caminho absoluto.
    original_labels = cal.LABELS_FILE
    antigo = Path(pasta) / "calibracao.json"
    cal.LABELS_FILE = str(antigo)
    migrado = antigo.with_suffix(antigo.suffix + ".migrado")
    salvo = salvo_mig = None
    try:
        # chave antiga (só número) significava evento; a nova traz a fonte
        antigo.write_text(_json.dumps({"7": "errado", "trilha:3": "certo"}),
                          encoding="utf-8")

        db.set_detection_label("evento", 7, "certo", "painel")   # já existe
        n = cal._migrar_json(db)

        rotulos = db.detection_labels()
        assert rotulos["trilha:3"] == "certo", rotulos
        # O que já estava no banco NÃO pode ser sobrescrito pelo arquivo:
        # quem rotulou pelo painel decidiu depois.
        assert rotulos["evento:7"] == "certo", \
            "migração não pode desfazer rótulo mais recente do painel"
        assert n == 1, f"devia importar só o que faltava, importou {n}"

        assert not antigo.exists(), "o JSON devia ter sido renomeado"
        assert migrado.exists(), "o original precisa ser preservado"

        # rodar de novo não duplica nem quebra
        assert cal._migrar_json(db) == 0
    finally:
        cal.LABELS_FILE = original_labels
    return "chave antiga normalizada; banco vence o arquivo; JSON preservado"


@teste
def chamada_traz_a_foto_da_melhor_deteccao():
    """Sem foto, conferir a chamada é confirmar um nome, não um rosto.

    E são essas confirmações que viram rótulo da calibração e denominador da
    medição de recall — conferência às cegas contamina as duas.
    """
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    c, pasta = _api_cliente("chamada_foto", host="127.0.0.1")
    api = importlib.import_module("api")
    db = api.db

    hoje = time.strftime("%Y-%m-%d")
    base = time.mktime(time.strptime(f"{hoje} 07:30:00", "%Y-%m-%d %H:%M:%S"))

    alfa = db.add_person("Alfa")
    beta = db.add_person("Beta")

    # Alfa vem do modo REALTIME: duas passagens, e a melhor NÃO é a primeira.
    db.add_event(alfa, "Alfa", 0.55, "20260101/fraca.jpg", 1)
    db.add_event(alfa, "Alfa", 0.91, "20260101/forte.jpg", 1)

    # Beta vem do modo CAPTURA: a foto sai de track_crops, em OUTRA base.
    t = db.add_track(base + 60, base + 61, 9,
                     [{"path": "20260101/ruim.jpg", "quality": 10.0, "face": "[]"},
                      {"path": "20260101/bom.jpg", "quality": 99.0, "face": "[]"}])
    db.resolve_track(t, beta, "Beta", 0.77, "[]")

    d = c.get("/attendance", params={"dia": hoje}).json()
    por_nome = {p["nome"]: p for p in d["presentes"]}
    assert set(por_nome) == {"Alfa", "Beta"}, d

    # A foto tem que ser a do MAIOR score, não a primeira nem a última.
    assert por_nome["Alfa"]["foto_url"] == "/snapshots/20260101/forte.jpg", \
        por_nome["Alfa"]
    assert por_nome["Alfa"]["foto_score"] == 0.91

    # Recorte de trilha usa a rota /tracks/, que fica em base diferente.
    # Montar /snapshots/ para ele dava 404 em tudo vindo do modo captura.
    assert por_nome["Beta"]["foto_url"].startswith("/tracks/"), por_nome["Beta"]
    assert "bom.jpg" in por_nome["Beta"]["foto_url"], "devia pegar o recorte de maior qualidade"

    # As duas rotas servem de verdade, cada uma da sua base.
    api.SNAP_BASE.joinpath("20260101").mkdir(parents=True, exist_ok=True)
    api.SNAP_BASE.joinpath("20260101/forte.jpg").write_bytes(b"\xff\xd8SNAP")
    api.TRACKS_BASE.joinpath("20260101").mkdir(parents=True, exist_ok=True)
    api.TRACKS_BASE.joinpath("20260101/bom.jpg").write_bytes(b"\xff\xd8CROP")

    r = c.get(por_nome["Alfa"]["foto_url"])
    assert r.status_code == 200 and r.content.endswith(b"SNAP"), r.status_code
    r = c.get(por_nome["Beta"]["foto_url"])
    assert r.status_code == 200 and r.content.endswith(b"CROP"), r.status_code

    # A rota nova tem a mesma proteção de caminho da antiga.
    assert c.get("/tracks/../../etc/passwd").status_code == 404

    # Quem não foi detectado não tem foto — e isso é informação, não erro:
    # marcar presente aí é o falso negativo que a medição procura.
    gama = db.add_person("Gama")
    d2 = c.get("/attendance", params={"dia": hoje}).json()
    ausente = next(p for p in d2["ausentes"] if p["nome"] == "Gama")
    assert "foto_url" not in ausente, ausente
    return ("foto é a de maior score; realtime em /snapshots e captura em "
            "/tracks; ambas servidas; ausente sem foto")


@teste
def recall_aborta_com_trilha_pendente_e_avisa_do_cooldown():
    """Dois jeitos de o relatório mentir por causa da configuração.

    Trilha `pendente` não casa com degrau nenhum do funil, então a passagem
    cairia em "nunca detectada" — culpando a câmera por lote não executado.
    E o cooldown do worker suprime evento repetido da mesma pessoa, o que
    produz o mesmo falso negativo.
    """
    import io
    from contextlib import redirect_stdout
    from pathlib import Path
    from scripts.measure_recall import _passagens_proximas, medir_passagens

    # --- a contagem de passagens dentro do cooldown ------------------------ #
    base = 1_700_000_000.0
    p = [{"nome": "Alfa", "ts": base}, {"nome": "Beta", "ts": base + 3},
         {"nome": "Alfa", "ts": base + 8},          # 8s < 15s -> suprimida
         {"nome": "Alfa", "ts": base + 40}]         # 32s depois -> ok
    assert _passagens_proximas(p, 15.0) == 1, _passagens_proximas(p, 15.0)
    assert _passagens_proximas(p, 0.0) == 0
    assert _passagens_proximas(p, 60.0) == 2, "8s e 40s ambos < 60s"

    # --- aborta quando há trilha pendente ---------------------------------- #
    db, ids, trilha = _banco_recall("recall_pendente")
    pasta = os.path.join(TMP, "recall_pendente")
    crop = [{"path": "c.jpg", "quality": 1.0, "face": "[]"}]
    db.add_track(base + 1, base + 2, 8, crop)        # fica 'pendente'

    csv_path = os.path.join(pasta, "reg.csv")
    with open(csv_path, "w", encoding="utf-8") as fh:
        fh.write("nome;hora;rodada\n")
        fh.write(f"Alfa;{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(base))};solo\n")

    class CfgFalso(dict):
        class _R:
            cosine_threshold = 0.363
        class _A:
            host, port = "127.0.0.1", 8000
        recognition, api = _R(), _A()

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = medir_passagens(db, CfgFalso(), Path(csv_path), 10.0,
                             time.strftime("%Y-%m-%d", time.localtime(base)))
    saida = buf.getvalue()
    assert rc == 1, f"devia abortar, retornou {rc}\n{saida}"
    assert "NÃO foram" in saida and "recognize_batch" in saida, saida
    assert "nunca detectada" not in saida.split("Rode primeiro")[0].split("⚠")[0], \
        "não devia imprimir o funil com dado incompleto"
    return "pendente aborta apontando o lote; cooldown conta passagens afetadas"


@teste
def camera_backend_por_plataforma():
    """Webcam por índice: V4L2 no Linux, DirectShow no Windows.

    V4L2 é API do Linux e não existe no Windows — pedi-la lá faz o
    VideoCapture não abrir, com o sintoma inútil "can't open camera by index".
    O projeto roda no Pi (Linux) e no PC da equipe (Windows), então a escolha
    tem que ser por plataforma.
    """
    import importlib
    real = sys.platform
    try:
        esperado = {"win32": cv2.CAP_DSHOW,
                    "linux": cv2.CAP_V4L2,
                    "darwin": cv2.CAP_ANY}
        for plat, backend in esperado.items():
            sys.platform = plat
            cam = importlib.reload(importlib.import_module("core.camera"))
            for fonte in (0, "0", "1"):
                _, b = cam._parse_source(fonte)
                assert b == backend, f"{plat} com {fonte!r}: {b} != {backend}"
            # RTSP e arquivo continuam no FFmpeg em toda plataforma
            for fonte in ("rtsp://host/stream", "video.avi"):
                _, b = cam._parse_source(fonte)
                assert b == cv2.CAP_FFMPEG, f"{plat} {fonte}: {b}"
            # /dev/video0 só faz sentido no Linux, e segue explícito
            assert cam._parse_source("/dev/video0")[1] == cv2.CAP_V4L2
    finally:
        sys.platform = real
        importlib.reload(importlib.import_module("core.camera"))

    # is_local_device precisa valer para webcam em QUALQUER plataforma: é o que
    # habilita pedir MJPG. Comparar com CAP_V4L2 deixava o Windows entregando
    # YUYV, que satura o barramento USB.
    import core.camera as cam
    for fonte in (0, "0"):
        c = cam.Camera(fonte)
        assert c.is_local_device, f"{fonte!r} devia ser dispositivo local"
    assert not cam.Camera("rtsp://host/stream").is_local_device
    return "DSHOW no Windows, V4L2 no Linux; RTSP no FFmpeg; MJPG habilitado"


# --------------------------------------------------------------------------- #
# correções da revisão de 2026-11
# --------------------------------------------------------------------------- #
def _status_worker(api, idade=0.0, **extra):
    """Escreve o facial-status.json como o worker escreveria, com `idade` s."""
    dados = {"mode": "captura", "updated_at": time.time() - idade, **extra}
    with open(api.STATUS_PATH, "w", encoding="utf-8") as fh:
        json.dump(dados, fh)


class _CameraFalsa:
    """Só registra se foi fechada. Abrir câmera de verdade aqui seria a webcam
    da máquina de quem roda o teste."""

    def __init__(self):
        self.fechada = False

    def stop(self):
        self.fechada = True


@teste
def cadastro_cancelar_nao_apaga_fora_da_sessao():
    """O id da sessão vem do cliente e virava caminho de rmtree.

    `".."` apagava data/snapshots inteiro e `"../amostras"` as fotos de
    cadastro de todo mundo. Agora só some a pasta de sessão que existia.
    """
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, pasta = _api_cliente("cancelar")
    snaps = os.path.join(pasta, "snaps")
    amostra = os.path.join(snaps, "amostras", "7", "a.jpg")
    passagem = os.path.join(snaps, "20260101", "p.jpg")
    for arq in (amostra, passagem):
        os.makedirs(os.path.dirname(arq), exist_ok=True)
        cv2.imwrite(arq, np.full((20, 20, 3), 80, np.uint8))

    for malicioso in ("..", "../amostras", "../20260101", "../../"):
        r = c.post("/enroll/cancel", json={"session_id": malicioso})
        assert r.status_code == 200, r.text
    assert os.path.exists(amostra), "cancelar com '..' apagou as amostras"
    assert os.path.exists(passagem), "cancelar com '..' apagou as passagens"

    # A própria storage recusa sair de enroll/, mesmo chamada direto
    import importlib
    api = importlib.import_module("api")
    api.store.remove_dir("enroll/..")
    api.store.remove_dir("enroll/../amostras")
    assert os.path.exists(amostra) and os.path.exists(passagem)

    # Sessão de verdade continua sendo limpa ao cancelar
    sid = c.post("/enroll/start", json={"name": "Teste"}).json()["session_id"]
    assert c.post("/enroll/capture", json={"session_id": sid}).json()["ok"]
    dir_sessao = os.path.join(snaps, "enroll", sid)
    assert os.path.isdir(dir_sessao)
    c.post("/enroll/cancel", json={"session_id": sid})
    assert not os.path.isdir(dir_sessao), "pasta da sessão cancelada ficou"
    return ("'..' e '../amostras' não apagam nada; sessão real some ao cancelar")


@teste
def faxina_solta_a_camera_quando_o_worker_volta():
    """A API abriu a webcam com o worker parado; o worker voltou e não
    conseguia mais abrir o dispositivo. A faxina tem que soltar na hora."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    # "0" = webcam: dispositivo exclusivo, o caso que importa
    _api_cliente("faxina_cam", **{"camera.rtsp_url": "0"})
    api = importlib.import_module("api")
    assert api._fonte_e_dispositivo_local()

    # batimento: vivo até 30s; "encerrado" vale como parado na hora
    _status_worker(api, idade=5)
    assert api._worker_vivo()
    _status_worker(api, idade=40)
    assert not api._worker_vivo(), "status de 40s ainda contava como vivo"
    _status_worker(api, idade=0, encerrado=True)
    assert not api._worker_vivo(), "worker que avisou que saiu contava como vivo"

    # worker no ar + câmera da API aberta -> solta, mesmo usada agora há pouco
    cam = _CameraFalsa()
    api._enroll_cam = cam
    api._camera_usada_em = time.time()
    _status_worker(api, idade=1)
    r = api._varrer_cadastro()
    assert r["camera_fechada"] == "worker no ar", r
    assert cam.fechada and api._enroll_cam is None

    # worker parado: câmera em uso recente fica; ociosa sem sessão fecha
    _status_worker(api, idade=600)
    cam = _CameraFalsa()
    api._enroll_cam = cam
    api._camera_usada_em = time.time()
    assert api._varrer_cadastro()["camera_fechada"] is None
    assert not cam.fechada, "fechou câmera que o preview estava usando"
    api._camera_usada_em = time.time() - api.CAMERA_OCIOSA_SEGUNDOS - 5
    assert api._varrer_cadastro()["camera_fechada"] == "ociosa"
    assert cam.fechada

    # /enroll/start não abre câmera local com o worker no ar, mesmo sem frame
    from fastapi.testclient import TestClient
    _status_worker(api, idade=1)
    api.FRAME_PATH.unlink()
    aberturas = []
    api._get_camera = lambda: aberturas.append(1)
    c = TestClient(api.app, client=("127.0.0.1", 45678))
    assert c.post("/enroll/start", json={"name": "X"}).status_code == 200
    assert not aberturas, "abriu a webcam com o worker no ar"
    return ("worker vivo só com status < 30s; câmera solta quando o worker "
            "volta e quando fica ociosa; start não disputa o dispositivo")


@teste
def faxina_expira_sessao_abandonada_e_pasta_orfa():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    c, pasta = _api_cliente("faxina_sessao")
    api = importlib.import_module("api")

    sid = c.post("/enroll/start", json={"name": "Abandonada"}).json()["session_id"]
    assert c.post("/enroll/capture", json={"session_id": sid}).json()["ok"]
    dir_sessao = os.path.join(pasta, "snaps", "enroll", sid)
    assert os.path.isdir(dir_sessao)

    # dentro do prazo, nada muda
    assert api._varrer_cadastro()["expiradas"] == []
    # passado o prazo, a sessão e as fotos dela somem
    depois = time.time() + api.SESSAO_EXPIRA_SEGUNDOS + 5
    r = api._varrer_cadastro(agora=depois)
    assert r["expiradas"] == [sid], r
    assert not os.path.isdir(dir_sessao), "fotos da sessão expirada ficaram"
    r = c.post("/enroll/capture", json={"session_id": sid})
    assert r.status_code == 404 and "expirada" in r.json()["detail"], r.text

    # usar a sessão renova o prazo: esta já estaria vencida sem o GET
    sid2 = c.post("/enroll/start", json={"name": "Ativa"}).json()["session_id"]
    api._sessions[sid2]["ultimo_uso"] = time.time() - api.SESSAO_EXPIRA_SEGUNDOS - 10
    assert c.get("/enroll/status", params={"session_id": sid2}).status_code == 200
    assert api._varrer_cadastro()["expiradas"] == [], "expirou sessão em uso"

    # pasta de sessão que não existe mais (API reiniciou no meio): velha sai,
    # recente fica
    velha = os.path.join(pasta, "snaps", "enroll", "orfa_velha")
    nova = os.path.join(pasta, "snaps", "enroll", "orfa_nova")
    for d in (velha, nova):
        os.makedirs(d, exist_ok=True)
    antigo = time.time() - api.SESSAO_EXPIRA_SEGUNDOS - 60
    os.utime(velha, (antigo, antigo))
    assert api._varrer_cadastro()["orfas"] == 1
    assert not os.path.isdir(velha) and os.path.isdir(nova)
    return ("sessão parada 15 min expira com as fotos; uso renova; pasta "
            "órfã velha removida, recente preservada")


@teste
def worker_publica_batimento_sem_depender_de_frame():
    """O status saía só a cada 5 min, junto do log. Com a câmera travada nem
    isso — e a API concluía 'worker parado' e tentava pegar a câmera."""
    import importlib
    from pathlib import Path
    w = importlib.reload(importlib.import_module("worker"))
    live = Path(TMP) / "batimento" / "live.jpg"
    live.parent.mkdir(parents=True, exist_ok=True)
    arq = live.with_name("facial-status.json")

    w.PARAR.clear()
    w.publicar_status(live, "captura", {"fixo": False, "pendentes": 3})
    primeiro = json.load(open(arq, encoding="utf-8"))["updated_at"]
    th = threading.Thread(target=w._batimento, args=(live, 0.2), daemon=True)
    th.start()
    try:
        time.sleep(0.8)
        st = json.load(open(arq, encoding="utf-8"))
    finally:
        w.PARAR.set()
        th.join(timeout=3)
        w.PARAR.clear()
    assert not th.is_alive(), "batimento não parou com PARAR"
    assert st["updated_at"] > primeiro, "batimento não republicou"
    assert st["mode"] == "captura" and st["pendentes"] == 3, \
        f"batimento perdeu o estado: {st}"
    assert w.STATUS_EVERY_SECONDS <= 10
    return "republica sozinho, mantém modo e extras, para com PARAR"


@teste
def fechamento_so_considera_pendencias_do_proprio_dia():
    """Trilha pendente de HOJE não pode impedir fechar ONTEM, nem tornar
    ontem 'incompleto' — e uma de ontem não trava hoje."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    c, pasta = _api_cliente("fechar_dia")
    from core.database import Database
    db = Database(os.path.join(pasta, "dados.db"))
    db.add_person("Ana")
    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    dia_hoje = time.strftime("%Y-%m-%d", time.localtime(meia))
    dia_ontem = time.strftime("%Y-%m-%d", time.localtime(meia - 12 * 3600))
    crop = [{"path": "x.jpg", "quality": 1.0, "face": "[]"}]

    db.add_track(meia + 9 * 3600, meia + 9 * 3600 + 1, 5, crop)   # hoje, pendente
    assert db.count_pending_tracks() == 1
    assert db.count_pending_tracks(meia - 86400, meia) == 0

    d = c.get("/attendance", params={"dia": dia_ontem}).json()
    assert d["completo"] is True and d["trilhas_pendentes"] == 0, d
    r = c.post("/attendance/close", json={"dia": dia_ontem, "autor": "Op"})
    assert r.status_code == 200, f"pendência de hoje travou ontem: {r.text}"

    r = c.post("/attendance/close", json={"dia": dia_hoje, "autor": "Op"})
    assert r.status_code == 409 and "deste dia" in r.json()["detail"], r.text
    assert c.get("/attendance", params={"dia": dia_hoje}).json()["completo"] is False
    return "ontem fecha com pendência de hoje; hoje continua travado pela sua"


@teste
def chamada_fechada_fica_congelada_e_versiona():
    """Dia fechado mudava sozinho: reprocessar trocava quem estava presente e
    a retenção de 30 dias devolvia todo mundo ausente, ainda 'conferida'."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    c, pasta = _api_cliente("congela")
    api = importlib.import_module("api")
    db = api.db
    snaps = os.path.join(pasta, "snaps")
    ana = db.add_person("Ana", "A1")
    bruno = db.add_person("Bruno", "B1")
    carla = db.add_person("Carla", "C1")
    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    dia = time.strftime("%Y-%m-%d", time.localtime(meia))
    crop = [{"path": "x.jpg", "quality": 1.0, "face": "[]"}]
    tid = db.add_track(meia + 7.5 * 3600, meia + 7.5 * 3600 + 1, 9, crop)
    db.resolve_track(tid, ana, "Ana", 0.81, "[]")
    db.add_event(bruno, "Bruno", 0.74, _arquivo(snaps, "20260101/b.jpg"), 1,
                 ts=meia + 7.6 * 3600)

    def presentes(r):
        return {p["nome"] for p in r["presentes"]}

    r = c.post("/attendance/close", json={"dia": dia, "autor": "Op"})
    assert r.status_code == 200 and r.json()["versao"] == 1, r.text
    d = c.get("/attendance", params={"dia": dia}).json()
    assert d["congelada"] and d["versao"] == 1 and d["conferida"], d
    assert d["fechamento"]["versao"] == 1 and d["aviso"] is None
    assert presentes(d) == {"Ana", "Bruno"}
    assert any(p.get("foto_url") for p in d["presentes"] if p["nome"] == "Bruno")

    # 1) reprocessar troca a trilha de pessoa: o dia fechado NÃO muda
    db.reset_processed_tracks()
    db.resolve_track(tid, carla, "Carla", 0.9, "[]")
    assert presentes(c.get("/attendance", params={"dia": dia}).json()) == \
        {"Ana", "Bruno"}, "reprocessamento alterou chamada fechada"
    # janela parcial recalcula (a versão é do dia inteiro) e diz que recalculou
    parcial = c.get("/attendance", params={"dia": dia, "inicio": "00:00"}).json()
    assert parcial["congelada"] is False and "Carla" in presentes(parcial)

    # 2) a retenção apaga os dados brutos e a foto: segue igual, sem link morto
    db.purge_tracks_before(time.time() + 86400)
    db.purge_events_before(time.time() + 86400, vacuum=False)
    os.remove(os.path.join(snaps, "20260101/b.jpg"))
    d = c.get("/attendance", params={"dia": dia}).json()
    assert presentes(d) == {"Ana", "Bruno"} and d["conferida"], d
    assert not any(p.get("foto_url") for p in d["presentes"]), \
        "versão congelada apontando para foto que a retenção apagou"

    # fechar de novo sem reabrir é recusado
    r = c.post("/attendance/close", json={"dia": dia, "autor": "Op"})
    assert r.status_code == 409 and "já está fechada" in r.json()["detail"], r.text

    # 3) reabrir com os dados brutos apagados parte da versão, não do zero
    r = c.delete("/attendance/close", params={"dia": dia}).json()
    assert r == {"reaberta": 1, "ultima_versao": 1}, r
    d = c.get("/attendance", params={"dia": dia}).json()
    assert d["congelada"] is False and d["ultima_versao"] == 1
    assert d["base"] and d["base"]["versao"] == 1, d["base"]
    assert presentes(d) == {"Ana", "Bruno"}, "reabertura começou do zero"
    assert all(p["detectado_pelo_sistema"] for p in d["presentes"])

    # 4) corrigir e fechar de novo gera a versão 2; a 1 fica no histórico
    assert c.post("/attendance/override", json={
        "dia": dia, "person_id": carla, "presente": True}).status_code == 200
    r = c.post("/attendance/close", json={"dia": dia, "autor": "Op2"})
    assert r.json()["versao"] == 2, r.text
    d = c.get("/attendance", params={"dia": dia}).json()
    assert d["versao"] == 2 and presentes(d) == {"Ana", "Bruno", "Carla"}
    assert d["correcoes"]["marcados_presentes"] == 1
    v1 = c.get("/attendance", params={"dia": dia, "versao": 1}).json()
    assert v1["versao"] == 1 and v1["versao_vigente"] is False and v1["aviso"]
    assert presentes(v1) == {"Ana", "Bruno"}
    hist = c.get("/attendance/versoes", params={"dia": dia}).json()
    assert [(v["versao"], v["vigente"]) for v in hist["versoes"]] == \
        [(1, False), (2, True)], hist
    assert c.get("/attendance", params={"dia": dia, "versao": 9}).status_code == 404

    # 5) exclusão completa (pedido LGPD) vale também para as versões
    #    congeladas. O modo padrão, que mantém o nome, tem teste próprio.
    c.delete(f"/people/{bruno}", params={"modo": "apagar"})
    d = c.get("/attendance", params={"dia": dia}).json()
    assert "Bruno" not in presentes(d) and d["total_presentes"] == 2, d
    assert d["total_cadastrados"] == 2
    v1 = c.get("/attendance", params={"dia": dia, "versao": 1}).json()
    assert presentes(v1) == {"Ana"}, "excluído continuou na versão antiga"
    c.delete(f"/people/{ana}", params={"anonimizar": "true"})
    d = c.get("/attendance", params={"dia": dia}).json()
    anon = [p for p in d["presentes"] if p["person_id"] is None]
    assert len(anon) == 1 and anon[0]["nome"] == "(removido)", d["presentes"]
    assert anon[0]["aluno_id"] is None and "Ana" not in presentes(d)
    assert d["total_presentes"] == 2 and d["sem_aluno_id"] == 0, d
    return ("reprocessamento e retenção não alteram o dia fechado; reabrir "
            "parte da versão; v2 com histórico; exclusão alcança as versões")


@teste
def recall_e_presenca_leem_a_versao_congelada():
    """Depois da retenção, o recall recalculado contava todo presente marcado
    à mão como perdido — o número caía sem o sistema ter piorado."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    import io
    from contextlib import redirect_stdout
    from scripts.measure_recall import medir_chamada
    from scripts.recognize_batch import presenca

    c, _ = _api_cliente("recall_congelado")
    api = importlib.import_module("api")
    db = api.db
    ids = {n: db.add_person(n) for n in ("Alfa", "Beta", "Delta")}
    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    dia = time.strftime("%Y-%m-%d", time.localtime(meia))
    crop = [{"path": "x.jpg", "quality": 1.0, "face": "[]"}]
    for i, n in enumerate(("Alfa", "Beta")):
        t = db.add_track(meia + 7 * 3600 + i * 20, meia + 7 * 3600 + i * 20 + 1,
                         8, crop)
        db.resolve_track(t, ids[n], n, 0.7, "[]")
    db.set_attendance_override(dia, ids["Delta"], True, "vi entrar", "Op")
    assert c.post("/attendance/close", json={"dia": dia}).json()["versao"] == 1

    db.purge_tracks_before(time.time() + 86400)      # a retenção passou

    buf = io.StringIO()
    with redirect_stdout(buf):
        assert medir_chamada(db) == 0
    saida = buf.getvalue()
    assert "2 de 3" in saida and "66.7%" in saida, saida
    assert "Delta" in saida, saida

    buf = io.StringIO()
    with redirect_stdout(buf):
        presenca(db, dia)
    saida = buf.getvalue()
    assert "Registro congelado (versão 1)" in saida, saida
    assert "PRESENTES (3)" in saida and "Alfa" in saida, saida
    return "recall 2/3 e relatório de presença iguais aos do dia fechado"


@teste
def versao_congelada_antes_da_troca_sai_com_aluno_id():
    """Versão congelada antes da troca matricula -> aluno_id tem `matricula`
    nas linhas e `sem_matricula` no topo. Servida como estava, a integração
    receberia `aluno_id: null` em todo mundo e `sem_aluno_id` acusando a
    turma inteira. O ID é completado ao servir, pelo cadastro atual, sem
    regravar o registro."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    c, _ = _api_cliente("versao_antiga")
    api = importlib.import_module("api")
    db = api.db
    ana = db.add_person("Ana", "AEFGH42")
    bia = db.add_person("Bia", "B-007")
    dia = "2026-10-01"
    # O formato exato que o _montar_chamada gravava antes da troca
    antigo = {
        "periodo": {"dia": dia}, "completo": True, "trilhas_pendentes": 0,
        "conferida": False, "fechamento": None,
        "total_cadastrados": 3, "total_presentes": 2, "sem_matricula": 0,
        "correcoes": {"marcados_presentes": 1, "marcados_ausentes": 0, "total": 1},
        "presentes": [
            {"person_id": ana, "matricula": "2026/0142", "nome": "Ana",
             "origem": "automatico", "detectado_pelo_sistema": True},
            {"person_id": bia, "matricula": "2026/0150", "nome": "Bia",
             "origem": "manual_presente", "detectado_pelo_sistema": False,
             "correcao": {"motivo": None, "autor": "Op", "em": "x"}},
        ],
        "ausentes": [
            {"person_id": None, "matricula": None, "nome": "(removido)",
             "origem": "nao_identificado", "detectado_pelo_sistema": False},
        ],
        "aviso": "Chamada NÃO conferida.",
    }
    db.close_attendance(dia, "Op", 2, 1, payload=antigo)
    # Bia sai do cadastro mantendo o histórico: o ID dela segue valendo
    assert c.delete(f"/people/{bia}").json()["modo"] == "manter_historico"

    d = c.get("/attendance", params={"dia": dia}).json()
    por_nome = {l["nome"]: l for l in d["presentes"] + d["ausentes"]}
    assert por_nome["Ana"]["aluno_id"] == "AEFGH42", por_nome["Ana"]
    assert por_nome["Bia"]["aluno_id"] == "B-007", "removida perdeu o ID"
    assert por_nome["(removido)"]["aluno_id"] is None, "anonimizada ganhou ID"
    assert not any("matricula" in l for l in por_nome.values()), \
        "a chave velha saiu na resposta junto com a nova"
    assert d["sem_aluno_id"] == 0 and "sem_matricula" not in d, d
    assert d["total_presentes"] == 2 and d["correcoes"]["marcados_presentes"] == 1

    p = c.get("/attendance/presentes", params={"dia": dia}).json()
    assert sorted(x["aluno_id"] for x in p["presentes"]) == ["AEFGH42", "B-007"], p
    assert p["meta"]["sem_aluno_id"] == 0 and p["total"] == 2, p

    # O registro guardado NÃO foi reescrito: completar é só na entrega
    guardado = db.attendance_version(dia)["payload"]
    assert "sem_matricula" in guardado
    assert all("aluno_id" not in l for l in guardado["presentes"]), guardado
    assert guardado["presentes"][0]["matricula"] == "2026/0142"
    return ("versão no formato antigo sai com o aluno_id do cadastro atual, "
            "sem_aluno_id 0 e sem a chave velha; anonimizada segue sem ID; "
            "payload guardado intacto")


@teste
def presentes_nao_acusa_falta_de_id_de_quem_nao_tem_cadastro():
    """`sem_aluno_id` da lista da merenda: só cadastro que dá para completar.

    Anonimizado e removido vêm com `aluno_id: null`, mas não têm cadastro
    para completar. Contá-los fazia a lista acusar "cadastro incompleto" que
    ninguém consegue corrigir — e a contagem divergia da do `/attendance`.
    """
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    c, _ = _api_cliente("presentes_sem_id")
    api = importlib.import_module("api")
    db = api.db
    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    dia = time.strftime("%Y-%m-%d", time.localtime(meia))

    ids = {"Ana": db.add_person("Ana", "A-1"),       # tem ID
           "Caio": db.add_person("Caio"),            # sem ID: cadastro incompleto
           "Duda": db.add_person("Duda"),            # sem ID, será removida
           "Eva": db.add_person("Eva", "E-5")}       # será anonimizada
    for i, (nome, pid) in enumerate(ids.items()):
        db.add_event(pid, nome, 0.8, f"{i}.jpg", 1, ts=meia + 7 * 3600 + i * 60)
    assert c.post("/attendance/close", json={"dia": dia}).status_code == 200
    c.delete(f"/people/{ids['Duda']}")                          # mantém histórico
    c.delete(f"/people/{ids['Eva']}", params={"modo": "anonimizar"})

    p = c.get("/attendance/presentes", params={"dia": dia}).json()
    nulos = sorted(x["nome"] for x in p["presentes"] if x["aluno_id"] is None)
    assert nulos == ["(removido)", "Caio", "Duda"], nulos   # os três vêm null
    assert p["total"] == 4, p
    assert p["meta"]["sem_aluno_id"] == 1, \
        f"só o Caio é cadastro corrigível: {p['meta']}"
    # e bate com a chamada completa, que usa a mesma regra
    d = c.get("/attendance", params={"dia": dia}).json()
    assert d["sem_aluno_id"] == p["meta"]["sem_aluno_id"], (d["sem_aluno_id"], p["meta"])
    return ("anonimizado e removido vêm null mas não contam; só o cadastro "
            "corrigível conta; igual ao /attendance")


# --------------------------------------------------------------------------- #
# envio à gestão (scripts/enviar_presentes.py) — sem rede
# --------------------------------------------------------------------------- #
_TOKEN_TESTE = "TOKEN-SECRETO-123"


class _Transporte:
    """Faz o papel do sistema de gestão: devolve as respostas pedidas, na
    ordem, e guarda o que recebeu. Exceção na lista é levantada (rede caiu)."""

    def __init__(self, *respostas):
        self.respostas = list(respostas)
        self.chamadas = []

    def __call__(self, url, cabecalhos, corpo, timeout):
        self.chamadas.append({"url": url, "cabecalhos": dict(cabecalhos),
                              "corpo": json.loads(corpo.decode("utf-8")),
                              "timeout": timeout})
        r = self.respostas.pop(0) if self.respostas else 200
        if isinstance(r, BaseException):
            raise r
        return r


def _cenario_envio(nome, **over):
    """API de teste com a integração configurada, e um dia fixo (23/11/2026)
    para o teste não depender da data em que roda."""
    import importlib
    cfg = {"integracao.url": "https://gestao.teste/presencas",
           "integracao.auth_header": "Authorization",
           "integracao.auth_prefixo": "Bearer ",
           "integracao.token": _TOKEN_TESTE,
           "integracao.horario": "09:30",
           "integracao.timeout_segundos": 7,
           "escola.id": "ESC-001"}
    cfg.update(over)
    c, _ = _api_cliente(nome, **cfg)
    api = importlib.import_module("api")
    meia = time.mktime((2026, 11, 23, 0, 0, 0, 0, 0, -1))
    return c, api.db, meia


def _enviar(meia, horas, *args, transporte=None, log=None):
    """Roda o script como o timer rodaria, às `horas` do dia de teste."""
    from scripts.enviar_presentes import main
    return main(list(args), transporte=transporte or _Transporte(),
                agora=meia + horas * 3600,
                log=(log.append if log is not None else (lambda _t: None)))


def _entregas(db):
    with db._connect() as con:
        return [dict(r) for r in con.execute(
            "SELECT dia, entrega, status, tentativas, proxima_tentativa, "
            "ultimo_erro FROM entregas ORDER BY dia, entrega")]


@teste
def envio_2xx_marca_enviada_e_nao_reenvia():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    import re
    c, db, meia = _cenario_envio("envio_ok")
    ana = db.add_person("Ana", "A-1")
    db.add_event(ana, "Ana", 0.9, "a.jpg", 1, ts=meia + 7 * 3600)

    t = _Transporte(200)
    assert _enviar(meia, 10, transporte=t) == 0
    assert len(t.chamadas) == 1, t.chamadas
    ch = t.chamadas[0]
    assert ch["url"] == "https://gestao.teste/presencas" and ch["timeout"] == 7
    assert ch["cabecalhos"]["Authorization"] == f"Bearer {_TOKEN_TESTE}"
    corpo = ch["corpo"]
    # a ordem e os campos do contrato
    assert list(corpo) == ["escola_id", "dia", "entrega", "gerado_em", "total",
                           "presentes", "meta"], list(corpo)
    assert corpo["escola_id"] == "ESC-001" and corpo["dia"] == "2026-11-23"
    assert corpo["entrega"] == 1 and corpo["total"] == 1
    assert corpo["presentes"] == [{"aluno_id": "A-1", "nome": "Ana"}]
    assert re.search(r"[+-]\d\d:\d\d$", corpo["gerado_em"]), \
        f"offset tem que ser -03:00, com dois-pontos: {corpo['gerado_em']}"
    # o mesmo que a rota de reconciliação devolve
    rota = c.get("/attendance/presentes", params={"dia": "2026-11-23"}).json()
    assert {k: rota[k] for k in ("escola_id", "dia", "total", "presentes", "meta")} \
        == {k: corpo[k] for k in ("escola_id", "dia", "total", "presentes", "meta")}

    assert [e["status"] for e in _entregas(db)] == ["enviada"]
    t2 = _Transporte()
    _enviar(meia, 10.1, transporte=t2)
    assert not t2.chamadas, "reenviou o que já tinha sido aceito"
    return ("2xx marca enviada e não reenvia; corpo na ordem do contrato, igual "
            "à rota de reconciliação; token no cabeçalho; offset -03:00")


@teste
def envio_falha_fica_na_fila_com_espera_crescente():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    c, db, meia = _cenario_envio("envio_falha")
    ana = db.add_person("Ana", "A-1")
    db.add_event(ana, "Ana", 0.9, "a.jpg", 1, ts=meia + 7 * 3600)

    t = _Transporte(503)
    _enviar(meia, 10, transporte=t)
    e = _entregas(db)[0]
    assert e["status"] == "pendente" and e["tentativas"] == 1, e
    assert e["ultimo_erro"] == "HTTP 503"
    assert abs(e["proxima_tentativa"] - (meia + 10 * 3600 + 60)) < 1, "1ª espera = 1 min"

    t2 = _Transporte()
    _enviar(meia, 10 + 30 / 3600, transporte=t2)           # 30 s depois
    assert not t2.chamadas, "tentou antes de vencer a espera"

    t3 = _Transporte(TimeoutError("lento"))
    agora = 10 + 61 / 3600
    _enviar(meia, agora, transporte=t3)
    e = _entregas(db)[0]
    assert e["status"] == "pendente" and e["tentativas"] == 2, e
    assert e["ultimo_erro"] == "timeout"
    assert abs(e["proxima_tentativa"] - (meia + agora * 3600 + 120)) < 1, "2ª = 2 min"

    # 401/403/408/429 e 5xx também voltam para a fila
    for status in (401, 403, 408, 429, 500, 502):
        _enviar(meia, 12, transporte=_Transporte(status))
        e = _entregas(db)[0]
        assert e["status"] == "pendente", (status, e)

    _enviar(meia, 14, transporte=_Transporte(200))
    assert _entregas(db)[0]["status"] == "enviada"
    # pendente velha aparece como alerta, mesmo sem recusa
    from core import envio
    db.add_event(db.add_person("Bia", "B-2"), "Bia", 0.9, "b.jpg", 1,
                 ts=meia + 7.5 * 3600)
    _enviar(meia, 15, transporte=_Transporte(503))
    r = envio.resumo(db, agora=meia + 15 * 3600 + 25 * 3600)
    assert r["pendentes"] == 1 and r["alerta"] is True, r
    return ("erro e timeout ficam pendentes com espera 1, 2... min; 401/403/408/"
            "429/5xx reenviáveis; pendente há mais de um dia vira alerta")


@teste
def envio_recusa_payload_ou_url_errados_e_mostra_na_tela():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    from core.envio import classificar_resposta
    for s in (200, 201, 204):
        assert classificar_resposta(s) == "enviada", s
    for s in (401, 403, 408, 429, 500, 503, 599):
        assert classificar_resposta(s) == "reenviar", s
    for s in (400, 404, 409, 422, 405, 301):
        assert classificar_resposta(s) == "recusada", s

    c, db, meia = _cenario_envio("envio_recusa")
    ana = db.add_person("Ana", "A-1")
    db.add_event(ana, "Ana", 0.9, "a.jpg", 1, ts=meia + 7 * 3600)
    _enviar(meia, 10, transporte=_Transporte(404))
    e = _entregas(db)[0]
    assert e["status"] == "recusada" and e["ultimo_erro"] == "HTTP 404", e

    t = _Transporte()
    _enviar(meia, 12, transporte=t)                         # horas depois
    assert not t.chamadas, "recusada não pode voltar a ser tentada sozinha"

    h = c.get("/health").json()["integracao"]
    assert h["recusadas"] == 1 and h["alerta"] is True, h
    assert h["ultimo_erro"] == "HTTP 404" and h["situacao"] == "ok", h
    assert h["erro_recusada"] == "HTTP 404" and h["erro_pendente"] is None, h

    # corrigida a causa, o comando devolve à fila
    t2 = _Transporte(200)
    _enviar(meia, 13, "--reenviar-recusadas", transporte=t2)
    assert len(t2.chamadas) == 1 and _entregas(db)[0]["status"] == "enviada"
    h = c.get("/health").json()["integracao"]
    assert h["recusadas"] == 0 and h["alerta"] is False, h
    return ("400/404/409/422 (e 3xx/outros 4xx) viram recusada, param e aparecem "
            "no /health com alerta; --reenviar-recusadas devolve à fila")


@teste
def envio_tela_mostra_o_erro_de_cada_situacao():
    """Recusa e pendência pedem ações diferentes. Com um "último erro" só, uma
    pendência com timeout depois de uma recusa por 404 fazia a faixa da
    recusa dizer "timeout" — e mandava procurar a causa errada."""
    from core.database import Database
    from core import envio
    pasta = os.path.join(TMP, "envio_erros")
    os.makedirs(pasta, exist_ok=True)
    db = Database(os.path.join(pasta, "e.db"))
    t = time.time()
    n = db.enfileirar_entrega("2026-11-22", "ESC-001", lambda n: {"entrega": n},
                              "a", t - 3 * 86400)
    db.registrar_tentativa("2026-11-22", n, "recusada", t - 100, "HTTP 404")
    m = db.enfileirar_entrega("2026-11-23", "ESC-001", lambda n: {"entrega": n},
                              "b", t - 2 * 86400)
    db.registrar_tentativa("2026-11-23", m, "pendente", t - 10, "timeout", t + 60)
    r = envio.resumo(db, agora=t)
    assert r["erro_recusada"] == "HTTP 404" and r["erro_pendente"] == "timeout", r
    assert r["ultimo_erro"] == "timeout", "o campo geral é o mais recente"
    assert r["recusadas"] == 1 and r["pendentes"] == 1 and r["alerta"] is True
    return "recusa mostra HTTP 404 e pendência mostra timeout, cada uma o seu"


@teste
def envio_so_gera_entrega_nova_quando_o_conteudo_muda():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    c, db, meia = _cenario_envio("envio_mudanca")
    ana = db.add_person("Ana", "A-1")
    bia = db.add_person("Bia", "B-2")
    db.add_event(ana, "Ana", 0.9, "a.jpg", 1, ts=meia + 7 * 3600)

    _enviar(meia, 10)
    _enviar(meia, 10.1)
    _enviar(meia, 10.2)
    assert [e["entrega"] for e in _entregas(db)] == [1], "conteúdo igual gerou entrega"

    # alguém novo passou: a entrega seguinte, com a lista inteira
    db.add_event(bia, "Bia", 0.9, "b.jpg", 1, ts=meia + 10.25 * 3600)
    t = _Transporte(503)                                    # e a rede caiu
    _enviar(meia, 10.3, transporte=t)
    assert t.chamadas[0]["corpo"]["entrega"] == 2
    assert t.chamadas[0]["corpo"]["total"] == 2

    # correção manual antes de a 2 sair: a 3 substitui a 2, que nunca sai
    db.set_attendance_override("2026-11-23", ana, False, "não veio", "Op")
    t2 = _Transporte(200)
    _enviar(meia, 11, transporte=t2)
    assert [ch["corpo"]["entrega"] for ch in t2.chamadas] == [3], t2.chamadas
    assert t2.chamadas[0]["corpo"]["total"] == 1
    estados = {e["entrega"]: e["status"] for e in _entregas(db)}
    assert estados == {1: "enviada", 2: "substituida", 3: "enviada"}, estados

    # fechar a chamada muda `conferida`: entrega nova
    assert c.post("/attendance/close", json={"dia": "2026-11-23"}).status_code == 200
    t3 = _Transporte(200)
    _enviar(meia, 12, transporte=t3)
    assert t3.chamadas[0]["corpo"]["entrega"] == 4
    assert t3.chamadas[0]["corpo"]["meta"]["conferida"] is True
    return ("conteúdo igual não gera entrega; passagem, correção e fechamento "
            "geram a seguinte; pendente velha vira substituida e não sai")


@teste
def envio_respeita_horario_e_pega_correcao_do_dia_anterior():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    c, db, meia = _cenario_envio("envio_horario")
    ana = db.add_person("Ana", "A-1")
    bia = db.add_person("Bia", "B-2")
    db.add_event(ana, "Ana", 0.9, "a.jpg", 1, ts=meia + 7 * 3600)

    t = _Transporte()
    _enviar(meia, 9, transporte=t)                          # antes das 09:30
    assert not t.chamadas and not _entregas(db), "enviou antes do horário"
    _enviar(meia, 9.5, transporte=t)                        # 09:30 em ponto
    assert len(t.chamadas) == 1

    # dia seguinte, 08:00 (antes do horário dele): alguém corrige o dia 23
    db.set_attendance_override("2026-11-23", bia, True, "veio", "Op")
    t2 = _Transporte()
    _enviar(meia, 24 + 8, transporte=t2)
    assert [(ch["corpo"]["dia"], ch["corpo"]["entrega"]) for ch in t2.chamadas] \
        == [("2026-11-23", 2)], t2.chamadas
    assert t2.chamadas[0]["corpo"]["total"] == 2

    # dia passado que nunca foi enviado só sai com --dia
    db.add_event(ana, "Ana", 0.9, "x.jpg", 1, ts=meia - 3 * 86400 + 7 * 3600)
    t3 = _Transporte()
    _enviar(meia, 24 + 10, transporte=t3)
    assert "2026-11-20" not in {ch["corpo"]["dia"] for ch in t3.chamadas}
    _enviar(meia, 24 + 10.1, "--dia", "2026-11-20", transporte=t3)
    assert ("2026-11-20", 1) in {(ch["corpo"]["dia"], ch["corpo"]["entrega"])
                                 for ch in t3.chamadas}
    return ("nada antes do horário; envio às 09:30; correção do dia anterior sai "
            "na manhã seguinte; dia nunca enviado só com --dia")


@teste
def envio_sem_config_nao_envia_nem_enfileira():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    c, db, meia = _cenario_envio("envio_sem_cfg", **{
        "integracao.url": "", "integracao.token": ""})
    ana = db.add_person("Ana", "A-1")
    db.add_event(ana, "Ana", 0.9, "a.jpg", 1, ts=meia + 7 * 3600)
    t, log = _Transporte(), []
    assert _enviar(meia, 10, transporte=t, log=log) == 0, "tem que sair com sucesso"
    assert not t.chamadas and not _entregas(db), "sem config não pode haver fila"
    assert any("não configurada" in l and "integracao.url" in l
               and "integracao.token" in l for l in log), log
    assert c.get("/health").json()["integracao"]["situacao"] == "nao_configurada"

    # sem horário: o agendamento não roda (mas --dia, manual, roda)
    c, db, meia = _cenario_envio("envio_sem_horario", **{"integracao.horario": ""})
    ana = db.add_person("Ana", "A-1")
    db.add_event(ana, "Ana", 0.9, "a.jpg", 1, ts=meia + 7 * 3600)
    t = _Transporte()
    _enviar(meia, 10, transporte=t)
    assert not t.chamadas and not _entregas(db)
    assert c.get("/health").json()["integracao"]["situacao"] == "sem_horario"
    _enviar(meia, 10, "--dia", "2026-11-23", transporte=t)
    assert len(t.chamadas) == 1
    return ("sem url/token: sai com 0, sem fila nem tentativa, situação no "
            "/health; sem horário o timer para, --dia ainda funciona")


@teste
def envio_dry_run_monta_e_mostra_sem_gravar_nem_enviar():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    c, db, meia = _cenario_envio("envio_dry", **{"integracao.url": ""})
    ana = db.add_person("Ana", "A-1")
    db.add_event(ana, "Ana", 0.9, "a.jpg", 1, ts=meia + 7 * 3600)
    t, log = _Transporte(), []
    _enviar(meia, 8, "--dry-run", "--dia", "2026-11-23", transporte=t, log=log)
    assert not t.chamadas, "dry-run enviou"
    assert not _entregas(db), "dry-run gravou na fila"
    assert db.estado_integracao("ultima_execucao") is None, "dry-run gravou estado"
    saida = "\n".join(log)
    # monta mesmo sem config e antes do horário: é para ver o payload antes
    assert '"entrega": 1' in saida and '"aluno_id": "A-1"' in saida, saida
    assert "Nada foi gravado nem enviado" in saida
    return "sem config e fora do horário, mostra o payload; não envia nem grava nada"


@teste
def envio_pula_dia_sem_ninguem_e_registra_no_health():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    c, db, meia = _cenario_envio("envio_vazio")
    db.add_person("Ana", "A-1")                             # cadastrada, ninguém passou
    t, log = _Transporte(), []
    _enviar(meia, 10, transporte=t, log=log)
    assert not t.chamadas and not _entregas(db), "mandou lista de um dia vazio"
    pulos = [l for l in log if "dia pulado" in l]
    assert len(pulos) == 1 and "nenhuma passagem" in pulos[0], log
    _enviar(meia, 10.1, transporte=t, log=log)
    assert len([l for l in log if "dia pulado" in l]) == 1, "repetiu o aviso"
    h = c.get("/health").json()["integracao"]
    assert h["dia_pulado"] == {"dia": "2026-11-23",
                               "motivo": "nenhuma passagem nem correção registrada no dia"}, h
    assert h["situacao"] == "ok" and h["ultima_execucao"], h
    return ("dia sem passagem nem correção não é enviado; o pulo vai uma vez ao "
            "log e fica no /health, separando 'não teve aula' de 'Pi fora do ar'")


@teste
def envio_nao_poe_token_nem_nome_no_log():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    import urllib.error
    c, db, meia = _cenario_envio("envio_sigilo")
    ana = db.add_person("Ana Sigilosa", "A-1")
    db.add_event(ana, "Ana Sigilosa", 0.9, "a.jpg", 1, ts=meia + 7 * 3600)
    log = []
    falha = urllib.error.URLError(OSError(
        f"falhou em https://gestao.teste/presencas?token={_TOKEN_TESTE}"))
    _enviar(meia, 10, transporte=_Transporte(falha), log=log)
    _enviar(meia, 11, transporte=_Transporte(422), log=log)
    texto = "\n".join(log) + "\n" + json.dumps(_entregas(db))
    texto += json.dumps(c.get("/health").json())
    assert _TOKEN_TESTE not in texto, "token vazou para log, banco ou /health"
    assert "Sigilosa" not in texto, "nome de criança vazou para log ou /health"
    assert _entregas(db)[0]["ultimo_erro"] == "HTTP 422"
    return "nem token nem nome no log, na coluna de erro ou no /health"


@teste
def envio_nao_segue_redirecionamento():
    """Servidores de verdade, só em 127.0.0.1 (sem internet). O urllib, por
    padrão, transforma POST redirecionado em GET sem corpo, leva o token para
    o endereço novo e devolve o 200 desse GET: a entrega ficava `enviada` sem
    a lista ter chegado."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from core.envio import classificar_resposta, transporte_http

    recebido_no_outro = []

    class Outro(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _responder(self):
            recebido_no_outro.append((self.command, self.headers.get("Authorization")))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = _responder

    class Gestao(BaseHTTPRequestHandler):
        """Responde com o código pedido no caminho: POST /301 → 301."""

        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            codigo = int(self.path.strip("/"))
            self.send_response(codigo)
            if 300 <= codigo < 400:
                self.send_header("Location",
                                 f"http://127.0.0.1:{outro.server_port}/destino")
            self.send_header("Content-Length", "0")
            self.end_headers()

    outro = HTTPServer(("127.0.0.1", 0), Outro)
    gestao = HTTPServer(("127.0.0.1", 0), Gestao)
    for s in (outro, gestao):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    cab = {"Content-Type": "application/json",
           "Authorization": f"Bearer {_TOKEN_TESTE}"}

    def post(codigo):
        return transporte_http(f"http://127.0.0.1:{gestao.server_port}/{codigo}",
                               cab, b'{"presentes": []}', 5)

    try:
        for codigo in (301, 302, 303, 307, 308):
            status = post(codigo)
            assert status == codigo, \
                f"{codigo} foi seguido e virou {status} ({classificar_resposta(status)})"
            assert classificar_resposta(status) == "recusada", codigo
        assert not recebido_no_outro, \
            f"o endereço do redirecionamento recebeu pedido com token: {recebido_no_outro}"
        # o caminho normal continua igual
        assert (post(200), post(404), post(503)) == (200, 404, 503)
    finally:
        for s in (outro, gestao):
            s.shutdown()
            s.server_close()
    return ("301/302/303/307/308 voltam como código e viram recusada; o endereço "
            "do redirecionamento não recebe nada; 2xx, 4xx e 5xx seguem iguais")


@teste
def envio_dia_pulado_sai_do_health_quando_alguem_chega_depois():
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    c, db, meia = _cenario_envio("envio_pulado_depois")
    ana = db.add_person("Ana", "A-1")
    bia = db.add_person("Bia", "B-2")
    _enviar(meia, 9.5)                                      # 09:30, ninguém passou
    h = c.get("/health").json()["integracao"]
    assert (h["dia_pulado"] or {}).get("dia") == "2026-11-23", h

    db.add_event(ana, "Ana", 0.9, "a.jpg", 1, ts=meia + 9.6 * 3600)   # 09:36
    t = _Transporte(200)
    _enviar(meia, 9.75, transporte=t)
    assert [ch["corpo"]["total"] for ch in t.chamadas] == [1], t.chamadas
    h = c.get("/health").json()["integracao"]
    assert h["dia_pulado"] is None, f"/health diz pulado um dia que foi enviado: {h}"

    # entrega de um dia não apaga o pulo de outro
    outro = {"dia": "2026-11-20", "motivo": "nenhuma passagem"}
    db.salvar_estado_integracao("dia_pulado", outro, meia)
    db.add_event(bia, "Bia", 0.9, "b.jpg", 1, ts=meia + 9.8 * 3600)
    _enviar(meia, 10, transporte=_Transporte(200))
    assert [e["entrega"] for e in _entregas(db)] == [1, 2]
    assert db.estado_integracao("dia_pulado") == outro
    return ("dia pulado às 09:30 que ganha passagem depois sai do /health ao ser "
            "enviado; o pulo de outro dia fica")


@teste
def painel_mostra_aviso_de_envio_parado():
    """O aviso tem que existir na tela e ser alimentado pelo /health — guarda
    estática, porque o teste não roda navegador."""
    import re
    js = open(os.path.join(RAIZ, "web", "app.js"), encoding="utf-8").read()
    html = open(os.path.join(RAIZ, "web", "index.html"), encoding="utf-8").read()
    assert 'id="aviso-integracao"' in html
    corpo = re.search(r"async function atualizarSaude\(\)\s*\{(.*?)\n\}", js, re.S)
    assert corpo and "desenharAvisoIntegracao(h.integracao)" in corpo.group(1)
    aviso = re.search(r"function desenharAvisoIntegracao\(i\)\s*\{(.*?)\n\}", js, re.S)
    assert aviso, "função do aviso sumiu"
    for campo in ("alerta", "recusadas", "pendente_mais_antiga_horas",
                  "erro_recusada", "erro_pendente"):
        assert campo in aviso.group(1), campo
    assert "innerHTML = \"\"" in aviso.group(1) and "faixa(" in aviso.group(1)
    return "aviso na aba Chamada alimentado pelo /health, montado com faixa()"


def _arquivo(base, rel, largura=40):
    caminho = os.path.join(base, rel)
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    cv2.imwrite(caminho, np.full((30, largura, 3), 120, np.uint8))
    return rel


@teste
def remover_aluno_mantem_nome_nas_chamadas_e_apaga_imagens():
    """Modo padrão: o aluno sai do cadastro e todas as imagens dele somem,
    mas o nome continua nas chamadas — presenças E faltas — dos dias em que
    estava matriculado. Chamada é registro escolar; o rosto é o dado sensível."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    from core.imagem import caminho_miniatura
    from pathlib import Path

    trilhas = os.path.join(TMP, "remover_aluno", "tracks")
    c, pasta = _api_cliente("remover_aluno", **{"tracking.crops_dir": trilhas})
    api = importlib.import_module("api")
    db, snaps = api.db, os.path.join(pasta, "snaps")
    ana = db.add_person("Ana", "2026/001")
    db.add_person("Bia", "2026/002")
    v = np.ones(128, np.float32) / np.sqrt(128)

    hoje = time.localtime()
    meia = time.mktime((hoje.tm_year, hoje.tm_mon, hoje.tm_mday, 0, 0, 0, 0, 0, -1))
    dia_de = lambda d: time.strftime("%Y-%m-%d", time.localtime(meia + d * 86400 + 3600))
    ontem, anteontem, hoje_s, amanha = dia_de(-1), dia_de(-2), dia_de(0), dia_de(1)

    # imagens de todas as origens: amostra, passagem, recorte limpo, trilha,
    # e uma miniatura ao lado de cada
    amostra = _arquivo(snaps, f"amostras/{ana}/a.jpg")
    db.add_embedding(ana, v, amostra, 500.0)
    ev = db.add_event(ana, "Ana", 0.9, _arquivo(snaps, "20260101/ev.jpg"), 1,
                      ts=meia + 7 * 3600,
                      crop_path=_arquivo(snaps, "20260101/recortes/ev_c.jpg"))
    tid = db.add_track(meia - 2 * 86400 + 7 * 3600, meia - 2 * 86400 + 7 * 3600 + 1,
                       8, [{"path": _arquivo(trilhas, "20260101/t.jpg"),
                            "quality": 1.0, "face": "[]"}])
    db.resolve_track(tid, ana, "Ana", 0.8, "[]")
    imagens = [Path(snaps) / amostra, Path(snaps) / "20260101/ev.jpg",
               Path(snaps) / "20260101/recortes/ev_c.jpg", Path(trilhas) / "20260101/t.jpg"]
    for img in list(imagens):
        m = caminho_miniatura(img, 128)
        cv2.imwrite(str(m), np.zeros((5, 5, 3), np.uint8))
        imagens.append(m)
    db.set_detection_label("evento", ev, "certo", "Op")

    # hoje: Ana presente, fechado (congelado com foto); ontem: Ana faltou, fechado
    assert c.post("/attendance/close", json={"dia": hoje_s}).status_code == 200
    assert c.post("/attendance/close", json={"dia": ontem}).status_code == 200
    d = c.get("/attendance", params={"dia": hoje_s}).json()
    assert next(p for p in d["presentes"] if p["nome"] == "Ana").get("foto_url")

    r = c.delete(f"/people/{ana}")                     # modo padrão
    assert r.status_code == 200 and r.json()["modo"] == "manter_historico", r.text

    # imagens: TODAS fora do disco, e a biometria fora do banco
    sobrou = [str(i) for i in imagens if i.exists()]
    assert not sobrou, f"imagens ficaram: {sobrou}"
    assert not db.load_gallery().ids, "embedding ficou: ela seria reconhecida"
    assert not os.path.isdir(os.path.join(snaps, "amostras", str(ana)))

    # cadastro: some da lista de pessoas e das buscas
    assert "Ana" not in {p["name"] for p in c.get("/people").json()}
    assert c.get(f"/people/{ana}/samples").status_code == 404
    assert c.get("/people/by-aluno-id/2026/001").status_code == 404

    # chamadas FECHADAS: o nome fica — presente hoje, ausente ontem — sem foto
    d = c.get("/attendance", params={"dia": hoje_s}).json()
    linha = next(p for p in d["presentes"] if p["nome"] == "Ana")
    assert linha["aluno_id"] == "2026/001" and linha["removido"] is True, linha
    assert "foto_url" not in linha, "link para foto apagada ficou na versão"
    assert d["total_presentes"] == 1 and d["sem_aluno_id"] == 0, d
    d = c.get("/attendance", params={"dia": ontem}).json()
    assert "Ana" in {p["nome"] for p in d["ausentes"]}, "a falta dela sumiu"

    # chamada ABERTA de antes da remoção: recalculada, e ela continua lá
    d = c.get("/attendance", params={"dia": anteontem}).json()
    linha = next(p for p in d["presentes"] if p["nome"] == "Ana")
    assert linha["removido"] is True and "foto_url" not in linha, linha
    assert linha["passagens"] == 1

    # dia DEPOIS da remoção: ela já não estava matriculada
    d = c.get("/attendance", params={"dia": amanha}).json()
    assert "Ana" not in {p["nome"] for p in d["presentes"] + d["ausentes"]}

    # a presença dela num dia em que estava matriculada ainda pode ser corrigida
    assert c.post("/attendance/override", json={
        "dia": anteontem, "person_id": ana, "presente": False}).status_code == 200

    # o rótulo e o nome da detecção sobrevivem (sem foto)
    det = c.get("/detections", params={"person_id": ana}).json()["deteccoes"]
    assert det and all(not x["foto_url"] for x in det), det

    # a matrícula fica livre para recadastrar a mesma criança
    r = c.post("/enroll/start", json={"name": "Ana", "aluno_id": "2026/001"})
    sid = r.json()["session_id"]
    assert c.post("/enroll/capture", json={"session_id": sid}).json()["ok"]
    nova = c.post("/enroll/finish", json={"session_id": sid})
    assert nova.status_code == 200 and nova.json()["id"] != ana, nova.text
    assert c.get("/people/by-aluno-id/2026/001").json()["id"] == nova.json()["id"]

    assert c.delete(f"/people/{nova.json()['id']}",
                    params={"modo": "xyz"}).status_code == 400
    return ("imagens e biometria apagadas; nome e matrícula ficam nas chamadas "
            "(presença e falta, fechadas e abertas); some dos dias seguintes; "
            "matrícula livre para recadastro")


@teste
def exclusao_leva_recorte_limpo_miniaturas_e_correcoes():
    """'Excluir' precisa excluir: o recorte limpo do realtime e as miniaturas
    ficavam no disco, e as correções de presença no banco."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    from core.imagem import caminho_miniatura
    from pathlib import Path

    for anonimizar in (False, True):
        c, pasta = _api_cliente(f"excl_total_{int(anonimizar)}")
        api = importlib.import_module("api")
        db, snaps = api.db, os.path.join(pasta, "snaps")

        alvo = db.add_person("Alvo")
        outra = db.add_person("Outra")
        v = np.ones(128, np.float32) / np.sqrt(128)
        db.add_embedding(alvo, v, _arquivo(snaps, f"amostras/{alvo}/a.jpg"), 1.0)
        ev = db.add_event(alvo, "Alvo", 0.9, _arquivo(snaps, "20260101/ev.jpg"), 1,
                          crop_path=_arquivo(snaps, "20260101/recortes/ev_crop.jpg"))
        # miniaturas como a API as gera, ao lado das originais
        minis = []
        for rel in ("20260101/ev.jpg", "20260101/recortes/ev_crop.jpg"):
            for lg in (128, 320):
                m = caminho_miniatura(Path(snaps) / rel, lg)
                cv2.imwrite(str(m), np.zeros((5, 5, 3), np.uint8))
                minis.append(m)
        db.set_attendance_override("2026-01-01", alvo, True, "veio", "Op")
        db.set_detection_label("evento", ev, "certo", "Op")
        # detecção de OUTRA pessoa corrigida para "era a Alvo"
        ev_outra = db.add_event(outra, "Outra", 0.5, "20260101/o.jpg", 1)
        db.set_detection_label("evento", ev_outra, "errado", "Op", pessoa_correta=alvo)

        # Os dois modos de exclusão COMPLETA. Anonimizar vai pela forma antiga
        # (?anonimizar=true), para provar que ela ainda funciona.
        params = {"anonimizar": "true"} if anonimizar else {"modo": "apagar"}
        r = c.delete(f"/people/{alvo}", params=params)
        assert r.status_code == 200, r.text
        assert r.json()["modo"] == ("anonimizar" if anonimizar else "apagar")

        for rel in ("20260101/ev.jpg", "20260101/recortes/ev_crop.jpg"):
            assert not os.path.exists(os.path.join(snaps, rel)), \
                f"{rel} ficou no disco (anonimizar={anonimizar})"
        sobrou = [str(m) for m in minis if m.exists()]
        assert not sobrou, f"miniaturas ficaram: {sobrou}"
        assert db.attendance_overrides("2026-01-01") == {}, "correção ficou"
        rotulos = db.detection_labels_detalhados()
        assert f"evento:{ev}" not in rotulos, "rótulo da pessoa excluída ficou"
        assert rotulos[f"evento:{ev_outra}"]["pessoa_correta"] == db.DESCONHECIDO, \
            "correção apontando para a excluída deveria virar 'ninguém cadastrado'"
        if anonimizar:
            linha = next(e for e in db.list_events(10) if e["id"] == ev)
            assert linha["crop_path"] is None and linha["snapshot_path"] is None

    # excluir UMA amostra leva as miniaturas dela
    c, pasta = _api_cliente("excl_amostra")
    api = importlib.import_module("api")
    snaps = os.path.join(pasta, "snaps")
    p = api.db.add_person("P")
    e1 = api.db.add_embedding(p, v, _arquivo(snaps, f"amostras/{p}/1.jpg"), 1.0)
    api.db.add_embedding(p, v, _arquivo(snaps, f"amostras/{p}/2.jpg"), 1.0)
    mini = caminho_miniatura(Path(snaps) / f"amostras/{p}/1.jpg", 320)
    cv2.imwrite(str(mini), np.zeros((5, 5, 3), np.uint8))
    assert c.delete(f"/embeddings/{e1}").status_code == 200
    assert not mini.exists(), "miniatura da amostra excluída ficou"
    return ("recorte limpo, snapshot e miniaturas apagados nos dois modos; "
            "correções e rótulos da pessoa saem; amostra leva a miniatura")


@teste
def rotulo_distingue_ninguem_cadastrado_de_nao_informado():
    """Os dois eram NULL: a tela lia 'ninguém cadastrado', a calibração lia
    'não informado'. Agora 'ninguém' é -1 e NULL é só 'não informado'."""
    import io
    from contextlib import redirect_stdout
    from scripts.calibrate_threshold import cobertura

    db, ids, _ = _banco_recall("ninguem")
    alfa = ids["Alfa"]
    e_ninguem = db.add_event(alfa, "Alfa", 0.40, "a.jpg", 1)
    e_sem_alvo = db.add_event(alfa, "Alfa", 0.39, "b.jpg", 1)
    e_beta = db.add_event(alfa, "Alfa", 0.41, "c.jpg", 1)
    db.set_detection_label("evento", e_ninguem, "errado", "Op",
                           pessoa_correta=db.DESCONHECIDO)
    db.set_detection_label("evento", e_sem_alvo, "errado", "Op")
    db.set_detection_label("evento", e_beta, "errado", "Op",
                           pessoa_correta=ids["Beta"])

    det = db.deteccoes_de(limit=10)
    por_id = {d["id"]: d for d in det}
    assert por_id[e_ninguem]["pessoa_correta"] == -1
    assert por_id[e_sem_alvo]["pessoa_correta"] is None
    # os dois sem identidade vão para o balde de desconhecidos
    balde = {d["id"] for d in db.deteccoes_de(db.DESCONHECIDO, limit=10)}
    assert {e_ninguem, e_sem_alvo} <= balde and e_beta not in balde, balde
    assert {d["id"] for d in db.deteccoes_de(ids["Beta"], limit=10)} == {e_beta}

    deteccoes = [{"fonte": "evento", "id": i, "score": s, "name": "Alfa"}
                 for i, s in ((e_ninguem, .40), (e_sem_alvo, .39), (e_beta, .41))]
    labels = {f"evento:{i}": "errado" for i in (e_ninguem, e_sem_alvo, e_beta)}
    buf = io.StringIO()
    with redirect_stdout(buf):
        cobertura(db, deteccoes, labels, {"chamada": 0, "manual": 3, "total": 3})
    saida = buf.getvalue()
    assert "Alfa -> Beta: 1x" in saida, saida
    assert "1 erro(s) de quem não é cadastrado" in saida, saida
    assert "1 erro(s) sem dizer de quem era" in saida, saida
    assert "None" not in saida, f"'ninguém' virou par de confusão: {saida}"
    return ("-1 = ninguém cadastrado, NULL = não informado; ambos no balde; "
            "calibração conta cada um no seu lugar")


@teste
def calibracao_review_nao_quebra_ao_revisar():
    """`--review` morria com NameError na primeira detecção a revisar."""
    import builtins
    import io
    from contextlib import redirect_stdout
    from core.config import Config
    from scripts.calibrate_threshold import review

    db, ids, trilha = _banco_recall("review")
    trilha(time.time(), "Alfa", 0.8)
    respostas = iter(["s", "q"])
    original = builtins.input
    builtins.input = lambda *_: next(respostas)
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            review(db, Config({"recognition": {"cosine_threshold": 0.363}}),
                   db.list_detections(), "127.0.0.1", 8000)
    finally:
        builtins.input = original
    assert "a revisar à mão" in buf.getvalue(), buf.getvalue()
    assert list(db.detection_labels().values()) == ["certo"]
    return "revisão roda, grava o rótulo respondido e sai no 'q'"


@teste
def limpeza_compacta_o_banco_de_verdade():
    """O VACUUM era pedido chamando purge de novo, que já não apagava nada —
    e sem nada apagado o VACUUM não rodava. Nunca rodou."""
    import subprocess
    from core.database import Database

    pasta = os.path.join(TMP, "vacuum")
    os.makedirs(pasta, exist_ok=True)
    banco = os.path.join(pasta, "dados.db")
    db = Database(banco)
    antigo = time.time() - 400 * 86400
    # Fecha a conexão explicitamente: em WAL os dados só chegam ao arquivo
    # principal no checkpoint, e o tamanho medido abaixo sairia enganoso.
    con = db._connect()
    con.executemany(
        "INSERT INTO events(person_id,name,score,ts,snapshot_path,is_known) "
        "VALUES(NULL,?,0.1,?,NULL,0)",
        [("x" * 400, antigo) for _ in range(3000)])
    con.commit()
    con.close()
    antes = os.path.getsize(banco)

    cfg = yaml.safe_load(open(os.path.join(RAIZ, "config.pi.example.yaml"),
                              encoding="utf-8"))
    cfg["storage"]["db_path"] = banco
    cfg["storage"]["snapshots_dir"] = os.path.join(pasta, "snaps")
    cfg["storage"]["live_path"] = os.path.join(pasta, "live.jpg")
    cfg["tracking"]["crops_dir"] = os.path.join(pasta, "tracks")
    caminho = os.path.join(pasta, "cfg.yaml")
    yaml.safe_dump(cfg, open(caminho, "w", encoding="utf-8"), allow_unicode=True)
    env = dict(os.environ, FACIAL_CONFIG=caminho, PYTHONPATH=RAIZ)
    r = subprocess.run([sys.executable, "scripts/cleanup_snapshots.py"],
                       cwd=RAIZ, env=env, capture_output=True, text=True,
                       encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "banco compactado" in r.stdout, r.stdout
    depois = os.path.getsize(banco)
    assert depois < antes / 2, f"banco não encolheu: {antes} -> {depois}"
    return f"banco de {antes // 1024} KB para {depois // 1024} KB após a limpeza"


@teste
def recorte_de_trilha_serve_miniatura():
    """`/tracks/` ignorava `largura` — o modo da escola nunca tinha miniatura."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    # crops_dir explícito: o padrão é o data/tracks real do projeto. E o
    # arquivo é escrito pelo caminho do TMP, não pelo TRACKS_BASE resolvido,
    # que tem o "ã" do usuário e faria o cv2.imwrite falhar calado.
    trilhas = os.path.join(TMP, "tracks_mini", "tracks")
    c, pasta = _api_cliente("tracks_mini", **{"tracking.crops_dir": trilhas})
    _arquivo(trilhas, "20260101/t.jpg", largura=400)
    r = c.get("/tracks/20260101/t.jpg", params={"largura": 128})
    assert r.status_code == 200, r.text
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 128, f"veio com {img.shape[1]}px"
    assert c.get("/tracks/20260101/t.jpg", params={"largura": 77}).status_code == 400
    return "recorte de 400px servido com 128px; largura livre recusada"


@teste
def url_da_camera_sem_senha_e_find_camera_no_cp1252():
    import subprocess
    from core.camera import url_sem_senha
    assert url_sem_senha("rtsp://admin:s3gr@do@10.0.0.5:554/x") == \
        "rtsp://admin:***@10.0.0.5:554/x"
    assert url_sem_senha("rtsp://10.0.0.5/x") == "rtsp://10.0.0.5/x"
    assert url_sem_senha("0") == "0"
    assert url_sem_senha("rtsp://host/caminho@x") == "rtsp://host/caminho@x"

    # Console cp1252 (Windows): imprimir ⚠ depois de importar o find_camera
    # tem que funcionar — antes, o processo morria com UnicodeEncodeError.
    env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONPATH=RAIZ)
    r = subprocess.run([sys.executable, "-c",
                        "import scripts.find_camera; print('\\u26a0 ok')"],
                       cwd=RAIZ, env=env, capture_output=True)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    return "senha mascarada (inclusive com @ na senha); ⚠ não derruba o find_camera"


@teste
def cadastro_avisa_e_marca_amostra_borrada():
    """Rosto borrado vira um embedding genérico, que atrai capturas ruins de
    OUTRAS pessoas — a causa confirmada da confusão lais -> bia. A captura
    avisa, a amostra fica marcada e a aba Pessoas aponta quais trocar."""
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"

    import importlib
    c, pasta = _api_cliente("nitidez")
    api = importlib.import_module("api")
    assert api.NITIDEZ_MINIMA == 300, api.NITIDEZ_MINIMA
    frame = os.path.join(pasta, "facial-frame.jpg")
    ruido = np.random.RandomState(3).randint(0, 255, (480, 640, 3), dtype=np.uint8)
    borrado = cv2.GaussianBlur(ruido, (0, 0), 8)

    # nítido (o ruído do _api_cliente): sem aviso, marcado como ok
    sid = c.post("/enroll/start", json={"name": "Teste"}).json()["session_id"]
    r = c.post("/enroll/capture", json={"session_id": sid}).json()
    assert r["ok"] and not r.get("aviso"), r
    assert r["samples"][0]["nitidez_baixa"] is False, r["samples"]

    # borrado: avisa, mas CAPTURA — o limiar depende da câmera
    cv2.imwrite(frame, borrado)
    r = c.post("/enroll/capture", json={"session_id": sid}).json()
    assert r["ok"] and r["count"] == 2, r
    assert r.get("aviso") and "nitidez baixa" in r["aviso"], r
    assert r["samples"][1]["nitidez_baixa"] is True, r["samples"]
    assert r["samples"][1]["nitidez"] < 300, r["samples"]

    # borrado E com duas pessoas em cena: os dois avisos juntos
    api.engine.detect = lambda img: [face_em(200, 150, 120), face_em(20, 20, 60)]
    r = c.post("/enroll/capture", json={"session_id": sid}).json()
    assert "MAIOR" in r["aviso"] and "nitidez baixa" in r["aviso"], r["aviso"]
    api.engine.detect = lambda img: [face_em(200, 150, 120)]

    # depois de concluir, a aba Pessoas diz quais trocar
    pid = c.post("/enroll/finish", json={"session_id": sid}).json()["id"]
    v = np.ones(128, np.float32) / np.sqrt(128)
    api.db.add_embedding(pid, v, None, None)       # amostra antiga, sem nitidez
    d = c.get(f"/people/{pid}/samples").json()
    marcas = sorted(str(a["nitidez_baixa"]) for a in d["samples"])
    assert marcas == ["False", "None", "True", "True"], marcas
    assert d["nitidez_minima"] == 300

    # "adicionar amostra" na aba Pessoas avisa do mesmo jeito
    r = c.post(f"/people/{pid}/samples").json()
    assert r["ok"] and r["nitidez_baixa"] is True and "nitidez" in r["aviso"], r

    # 0 desliga: nada de aviso nem de marca
    c2, pasta2 = _api_cliente("nitidez_off", **{"enroll.nitidez_minima": 0})
    cv2.imwrite(os.path.join(pasta2, "facial-frame.jpg"), borrado)
    sid = c2.post("/enroll/start", json={"name": "X"}).json()["session_id"]
    r = c2.post("/enroll/capture", json={"session_id": sid}).json()
    assert r["ok"] and not r.get("aviso"), r
    assert r["samples"][0]["nitidez_baixa"] is None, r["samples"]
    return ("borrada avisa e é capturada mesmo assim; marca na sessão e na aba "
            "Pessoas; amostra antiga fica sem marca; 0 desliga")


@teste
def painel_revalida_arquivos_sem_baixar_de_novo():
    """Depois de atualizar o Pi, o navegador seguia com o app.js antigo.

    `no-cache` faz o navegador perguntar a cada abertura; sem mudança, o
    servidor responde 304 sem corpo — a pergunta custa poucos bytes.
    """
    try:
        import fastapi.testclient  # noqa: F401
    except ImportError:
        return "PULADO: fastapi.testclient indisponível"
    if not os.path.isdir(os.path.join(RAIZ, "web")):
        return "PULADO: interface web ainda não existe"

    c, _ = _api_cliente("cache_painel")
    tamanhos = []
    for arq in ("/painel/", "/painel/app.js", "/painel/style.css"):
        r = c.get(arq)
        assert r.status_code == 200, f"{arq}: {r.status_code}"
        assert r.headers.get("cache-control") == "no-cache", (arq, r.headers)
        etag = r.headers.get("etag")
        assert etag, f"{arq} sem ETag: sem ela não há como responder 304"
        tamanhos.append(len(r.content))

        # A revalidação: mesmo arquivo -> 304, sem corpo
        r2 = c.get(arq, headers={"If-None-Match": etag})
        assert r2.status_code == 304, f"{arq}: revalidação deu {r2.status_code}"
        assert not r2.content, f"{arq}: 304 não deveria trazer o arquivo"

    # As fotos seguem com cache longo: elas nunca mudam
    import importlib
    api = importlib.import_module("api")
    foto = os.path.join(str(api.SNAP_BASE), "20260101", "f.jpg")
    _arquivo(os.path.join(TMP, "cache_painel", "snaps"), "20260101/f.jpg")
    r = c.get("/snapshots/20260101/f.jpg")
    assert r.status_code == 200, (foto, r.status_code)
    assert "max-age=86400" in r.headers.get("cache-control", ""), r.headers
    return (f"no-cache + ETag nos 3 arquivos ({sum(tamanhos) // 1024} KB); "
            "revalidação responde 304 sem corpo; fotos mantêm cache de 1 dia")


@teste
def painel_monta_aviso_como_texto_e_dia_pelo_servidor():
    """Guardas estáticas do app.js para duas regressões fáceis de reintroduzir."""
    import re
    fonte = open(os.path.join(RAIZ, "web", "app.js"), encoding="utf-8").read()
    corpo = re.search(r"function faixa\([^)]*\)\s*\{(.*?)\n\}", fonte, re.S)
    assert corpo, "não achei a função faixa"
    assert "innerHTML" not in corpo.group(1), "faixa voltou a usar innerHTML"
    assert "<b>" not in fonte and "<code>" not in fonte, \
        "HTML em string: monte com negrito()/codigo()"
    assert not re.search(r"toISOString\(\)\.slice\(0,\s*10\)", fonte), \
        "dia em UTC: depois das 21h vira o dia seguinte"
    assert "worker_live_age_seconds" not in fonte, \
        "indicador do worker deve usar o batimento (worker_ativo)"

    sh = open(os.path.join(RAIZ, "install_pi.sh"), encoding="utf-8").read()
    assert "disable --now facial-batch.timer" not in sh, \
        "instalador voltou a desligar o lote"
    return "faixa sem innerHTML; sem data UTC; instalador mantém o lote ligado"


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #
def main() -> int:
    global TMP
    filtro = sys.argv[1] if len(sys.argv) > 1 else ""
    selecionados = [t for t in TESTES if filtro in t.__name__]
    if not selecionados:
        print(f"Nenhum teste corresponde a {filtro!r}.")
        return 1

    TMP = tempfile.mkdtemp(prefix="facial-teste-")
    print(f"opencv {cv2.__version__} | numpy {np.__version__} | tmp {TMP}\n")
    falhas = []
    try:
        for fn in selecionados:
            nome = fn.__name__.replace("_", " ")
            try:
                detalhe = fn() or ""
                print(f"  [ok] {nome}")
                if detalhe:
                    print(f"       {detalhe}")
            except AssertionError as exc:
                falhas.append((fn.__name__, f"asserção: {exc}"))
                print(f"  [XX] {nome}\n       asserção: {exc}")
            except Exception as exc:                    # noqa: BLE001
                falhas.append((fn.__name__, f"{type(exc).__name__}: {exc}"))
                print(f"  [XX] {nome}\n       {type(exc).__name__}: {exc}")
    finally:
        os.environ.pop("FACIAL_CONFIG", None)
        shutil.rmtree(TMP, ignore_errors=True)

    print(f"\n{len(selecionados) - len(falhas)}/{len(selecionados)} passaram")
    for nome, motivo in falhas:
        print(f"  FALHOU {nome}: {motivo}")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
