"""Hauptstudie: Pipeline über Instanzen (Instanzgröße × Seed × deg).

Je Problem ("shortest_path" | "knapsack") und Instanzgröße läuft für jeden Seed und jeden
Polynomgrad deg dieselbe Kette:

1. Instanz und Daten: Der Seed legt die Instanz fest (Matrix B, beim Knapsack zusätzlich die
   Gewichte) und erzeugt n_test + n_train Beobachtungen (x, c). Gleicher Seed, anderes deg:
   gleiche Instanz und gleiche Merkmale, nur die Kostenfunktion ändert sich.
2. Training: jedes Modell aus ``MODELS`` (Familie, Trainingsziel), z. B. lineare Regression
   mit MSE und mit SPO+. Gleicher Seed -> gleiche Initialisierung und Batch-Reihenfolge.
3. Optimierung der Testinstanzen mit der Vorhersage, Bewertung über MSE und normierten Regret.
4. Erklärung: modellspezifische Wichtigkeit (lineares Modell: Koeffizienten, EBM: mittlerer
   Betrag der Formfunktionen, MLP: mittlerer Betrag der SHAP-Werte) und PFI mit ΔMSE, ΔMSE skalenbereinigt und ΔRegret (je
   Permutation neu optimiert).
5. Laufzeiten: Lösen der Trainingsentscheidungen (nur SPO+), Training, SHAP (nur MLP), Lösen der
   Testmenge, PFI.

Die wahre Kostenfunktion E[c|x] des Generators läuft als Referenz mit (model = "truth").

Varianten: A = lineare Regression mit MSE und SPO+ (``fit_linear``), B = Explainable Boosting
Machine mit MSE (``fit_ebm``), C = mehrschichtiges Perzeptron mit MSE und SPO+, erklärt über
exakte SHAP-Werte (``fit_mlp``). Weitere Modelle: eine Funktion
``fit_<familie>(om, X, C, loss, seed, cfg) -> Fitted`` schreiben, in ``FAMILIES`` eintragen und
über ``Config.models`` bzw. ``--models`` aufrufen. PFI, Bewertung und Speichern bleiben gleich.

Generatoren (``Config.design`` bzw. ``--design``): "pyepo" (Standard der Literatur) oder
"planted" (eigener Generator aus der Vorstudie mit kritischen, ablenkenden und Rauschmerkmalen).
Die Ergebnisse liegen getrennt unter results/study/<design>/<problem>/size<k>/.

Modelle lassen sich nachträglich ergänzen: ``run`` rechnet je Instanzgröße nur die Modelle, die
in models.csv noch fehlen, und hängt sie an die vorhandenen Tabellen an. Daten, Instanzen und
Permutationen hängen nur vom Seed ab, die Vergleiche mit schon gerechneten Modellen bleiben
also gepaart.

Zwischenspeicher: Alle Auswertungen lesen nur die gespeicherten Tabellen. Zusätzlich speichert
``run`` die Testvorhersagen jedes Modells (predictions_<modell>.npz, nicht in Git), sodass neue
Kennzahlen auf den Vorhersagen ohne erneutes Training berechnet werden können
(``prediction_quality``). Für schon gerechnete Modelle holt ``cache_predictions`` das einmalig nach.

Aufruf (Repo-Wurzel):
    uv run python src/study.py --problem knapsack            # Standardraster
    uv run python src/study.py --problem shortest_path --quick  # Funktionstest in Sekunden
    uv run python src/study.py --problem knapsack --models ebm:mse  # Variante B ergänzen
    # beide Generatoren, beide Probleme, alle Modelle (vorhandene werden übersprungen):
    caffeinate -i uv run python src/study.py --problem shortest_path knapsack --design pyepo planted --models linear:mse linear:spo+ ebm:mse mlp:mse mlp:spo+

Fortschritt und Zwischenstand: Jeder fertige Job wird sofort gesichert (_jobs.nosync/ im Ordner der
Instanzgröße); nach einem Abbruch denselben Befehl erneut starten, dann wird nur der Rest gerechnet.
Je Job steht eine Zeile mit Restzeit, CPU-Zeit und Arbeitsspeicher in results/study/run.log.
"""

import argparse
import json
import os
import pickle
import platform
import resource
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from functools import lru_cache, partial
from importlib.metadata import version
from itertools import product
from math import factorial
from multiprocessing import get_context
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyepo
import torch
from interpret.glassbox import ExplainableBoostingRegressor
from scipy import stats
from scipy.stats import rankdata
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import prestudy as ps  # Generatoren, Optimierungsmodelle, Skalenanpassung

RESULTS = ps.ROOT / "results" / "study"
DEFAULT_SIZES = {"shortest_path": (5, 10), "knapsack": (16, 32)}
FEATURES = [f"x{j + 1}" for j in range(ps.P)]


# --- Konfiguration -----------------------------------------------------------

@dataclass(frozen=True)
class Config:
    """Versuchsraster und Hyperparameter eines Laufs (wird als meta.json mitgespeichert)."""

    problem: str = "shortest_path"
    sizes: tuple = ()                  # leer -> DEFAULT_SIZES[problem]
    seeds: tuple = tuple(range(10))    # je Seed eine Instanz mit eigenen Daten
    degs: tuple = (1, 2, 4, 6)
    noise: float = 0.5
    n_train: int = 1000
    n_test: int = 1000
    K: int = 10                        # Permutationen je Merkmal in der PFI
    steps: int = 3000                  # Gradientenschritte je Training
    lr: float = 1e-2
    batch_size: int = 32
    design: str = "pyepo"              # Generator; "planted" = eigener Generator aus der Vorstudie
    models: tuple = (("linear", "mse"), ("linear", "spo+"))

    def __post_init__(self):
        if not self.sizes:
            object.__setattr__(self, "sizes", DEFAULT_SIZES[self.problem])


QUICK = dict(seeds=(0, 1), degs=(1, 6), n_train=200, n_test=200, K=2, steps=200)
QUICK_RESULTS = ps.ROOT / "results" / "study_quick"


# --- Modelle -----------------------------------------------------------------

@dataclass
class Fitted:
    """Trainiertes Modell: Vorhersagefunktion, modellinhärente Wichtigkeit und Laufzeiten."""

    predict: Callable[[np.ndarray], np.ndarray]
    inherent: np.ndarray | None = None     # Wichtigkeit je Merkmal (Länge p) oder None
    coef: np.ndarray | None = None         # lineares Modell: Gewichte (d × p)
    coef_init: np.ndarray | None = None    # ... und ihre Startwerte
    intercept: np.ndarray | None = None
    t_label: float = 0.0                   # Lösen der wahren Trainingsentscheidungen (nur SPO+)
    t_train: float = 0.0                   # Trainingsschleife
    t_explain: float = 0.0                 # Berechnung der SHAP-Werte (nur MLP)
    per_target: np.ndarray | None = None   # Wichtigkeit je Ausgang und Merkmal (d × p), z. B. EBM
    explain: Callable | None = None        # post hoc: X_test -> per_target (MLP: SHAP), läuft in _job
    model: object = None                   # zugrunde liegendes Modell (zum Ansehen, wird nicht gespeichert)


# EBM: rein additiv, also ohne paarweise Wechselwirkungen, damit jede Formfunktion genau einem
# Merkmal gehört. Sonst Standardwerte von interpret (14 äußere Bags, 15 % der Trainingsdaten für
# Early Stopping). n_jobs = 1, weil run() schon über Instanzen parallelisiert.
EBM_PARAMS = dict(interactions=0, n_jobs=1)

# MLP (Variante C): zwei verdeckte Schichten mit je 64 Neuronen und ReLU. Lernrate 0,001
# (Voreinstellung von Adam) statt cfg.lr = 0,01 der linearen Regression: Mit 0,01 passt sich das
# Netz beim SPO+-Verlust stark an die Trainingsdaten an (Prüfung 09.12.2026: Trainings-Regret
# 0,009, Test-Regret 0,087 bei SP5, deg 6; mit 0,001 Test-Regret 0,064). Sonst gleiche
# Einstellungen wie Variante A. SHAP-Hintergrund: zufällig gezogene Trainingsbeobachtungen.
MLP_PARAMS = dict(hidden=(64, 64), lr=1e-3, shap_background=100)


def _train(build, om, X, C, loss, seed, cfg):
    """Gemeinsames PyTorch-Training der Varianten A und C, mit MSE oder SPO+.

    Beide Trainingsziele: Adam, gleiche Schrittzahl, linear auf 0 fallende Lernrate, zufällige
    Initialisierung (torch-Standard) mit gleichem Seed, also gleiche Startwerte und gleiche
    Batch-Reihenfolge. ``build(p, d)`` erzeugt das Modell, nachdem der Seed gesetzt ist.
    Gibt das trainierte Modell, die Startwerte (state_dict) und die Laufzeiten zurück.
    """
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    tensors = [torch.tensor(X, dtype=torch.float32), torch.tensor(C, dtype=torch.float32)]
    if loss == "spo+":
        W, z = ps.solve(om, C)
        tensors += [torch.tensor(W, dtype=torch.float32), torch.tensor(z, dtype=torch.float32)]
    t_label = time.perf_counter() - t0

    loader = DataLoader(TensorDataset(*tensors), batch_size=cfg.batch_size, shuffle=True)
    model = build(X.shape[1], C.shape[1])
    init = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    spo = pyepo.func.SPOPlus(om) if loss == "spo+" else None
    epochs = int(np.ceil(cfg.steps / len(loader)))
    sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, total_iters=epochs * len(loader))

    t0 = time.perf_counter()
    for _ in range(epochs):
        for batch in loader:
            pred = model(batch[0])
            l = spo(pred, *batch[1:]) if spo else nn.functional.mse_loss(pred, batch[1])
            opt.zero_grad()
            l.backward()
            opt.step()
            sched.step()
    t_train = time.perf_counter() - t0
    return model, init, t_label, t_train


def _torch_predict(model):
    def predict(X):
        with torch.no_grad():
            return model(torch.tensor(X, dtype=torch.float32)).numpy()
    return predict


def fit_linear(om, X, C, loss, seed, cfg):
    """Lineare Regression x -> ĉ (d Ausgänge), trainiert mit MSE oder SPO+ (Variante A).

    Modellinhärente Wichtigkeit von x_j: ‖W[:, j]‖₂ · sd(x_j), also wie stark sich die Vorhersage
    über alle Kanten bzw. Items ändert, wenn x_j um eine Standardabweichung steigt.
    """
    model, init, t_label, t_train = _train(nn.Linear, om, X, C, loss, seed, cfg)
    coef = model.weight.detach().numpy().copy()
    return Fitted(
        predict=_torch_predict(model),
        inherent=np.linalg.norm(coef, axis=0) * X.std(0),
        coef=coef, coef_init=init["weight"], intercept=model.bias.detach().numpy().copy(),
        t_label=t_label, t_train=t_train, model=model,
    )


def mlp(p, d, hidden=MLP_PARAMS["hidden"]):
    """Mehrschichtiges Perzeptron p -> hidden -> d mit ReLU zwischen den Schichten."""
    layers, width = [], p
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    return nn.Sequential(*layers, nn.Linear(width, d))


def shap_values(predict, X, background, chunk=200_000):
    """Exakte interventionelle SHAP-Werte über alle 2^p Teilmengen der Merkmale (n × d × p).

    Wert einer Teilmenge S für Beobachtung i: v_i(S) = Mittel über die Hintergrundbeobachtungen b
    von f(x_i auf S, b sonst). SHAP-Wert φ_ij = Σ_{S ∌ j} |S|! (p − |S| − 1)! / p! · (v_i(S ∪ {j}) − v_i(S)).
    Bei p = 5 sind das 32 Teilmengen; Kernel SHAP mit allen Teilmengen liefert dieselben Werte.
    Es gilt Σ_j φ_ij = f(x_i) − Mittel_b f(b).
    """
    n, p = X.shape
    k = len(background)
    v = []
    for S in range(2 ** p):
        on = np.array([(S >> j) & 1 for j in range(p)], dtype=bool)
        if on.all():
            v.append(predict(X).astype(np.float64))
            continue
        Z = np.repeat(background[None], n, axis=0)  # n × k × p
        Z[:, :, on] = X[:, None, on]
        Z = Z.reshape(-1, p)
        out = np.concatenate([predict(Z[i:i + chunk]) for i in range(0, len(Z), chunk)])
        v.append(out.reshape(n, k, -1).mean(1, dtype=np.float64))
    weight = [factorial(s) * factorial(p - s - 1) / factorial(p) for s in range(p)]
    phi = np.zeros(v[0].shape + (p,))
    for S in range(2 ** p):
        s = bin(S).count("1")
        for j in range(p):
            if not (S >> j) & 1:
                phi[:, :, j] += weight[s] * (v[S | 1 << j] - v[S])
    return phi


def shap_background(Xtr, seed):
    """Hintergrund für SHAP: MLP_PARAMS["shap_background"] zufällige Trainingsbeobachtungen (Seed der Instanz)."""
    rng = np.random.default_rng(seed)
    return Xtr[rng.choice(len(Xtr), MLP_PARAMS["shap_background"], replace=False)]


def fit_mlp(om, X, C, loss, seed, cfg):
    """Mehrschichtiges Perzeptron x -> ĉ (Variante C), trainiert mit MSE oder SPO+ wie fit_linear.

    Wichtigkeit (post hoc): exakte SHAP-Werte (``shap_values``) für die Testbeobachtungen, also
    dieselben Beobachtungen wie bei der PFI; Hintergrund = ``MLP_PARAMS["shap_background"]``
    zufällige Trainingsbeobachtungen. Je Ausgang und Merkmal der mittlere Betrag (``per_target``),
    über die d Ausgänge gemittelt (``inherent``), also genauso aggregiert wie bei der EBM. Berechnet
    wird das in ``_job`` über ``Fitted.explain``, weil nur dort die Testdaten vorliegen.
    """
    model, _, t_label, t_train = _train(mlp, om, X, C, loss, seed, replace(cfg, lr=MLP_PARAMS["lr"]))
    model.eval()
    predict = _torch_predict(model)
    background = shap_background(X, seed)
    return Fitted(
        predict=predict, explain=lambda Xe: np.abs(shap_values(predict, Xe, background)).mean(0),  # d × p
        t_label=t_label, t_train=t_train, model=model,
    )


def fit_ebm(om, X, C, loss, seed, cfg):
    """Explainable Boosting Machine (Variante B): je Ausgang (Kante bzw. Item) ein additives Modell.

    ĉ_e = β_e + Σ_j f_ej(x_j) mit einer Formfunktion f_ej je Merkmal. Die EBM sagt nur eine
    Zielgröße vorher, für d Kosten werden also d Modelle trainiert, alle mit demselben Seed. Nur
    MSE: Die EBM wird über Boosting mit eingebautem Verlust trainiert, SPO+ ist nicht möglich.
    Modellinhärente Wichtigkeit von x_j: mittlerer Betrag von f_ej(x_j) auf den Trainingsdaten
    (``term_importances``), gemittelt über die d Ausgänge; ``per_target`` hält die Werte je Ausgang.
    """
    if loss != "mse":
        raise ValueError("EBM nur mit MSE (eigener Verlust wie SPO+ nicht möglich)")
    t0 = time.perf_counter()
    models = [ExplainableBoostingRegressor(random_state=seed, **EBM_PARAMS).fit(X, C[:, e])
              for e in range(C.shape[1])]
    t_train = time.perf_counter() - t0
    per_target = np.array([m.term_importances() for m in models])  # d × p
    return Fitted(
        predict=lambda X: np.column_stack([m.predict(X) for m in models]),
        inherent=per_target.mean(0), per_target=per_target, model=models, t_train=t_train,
    )


FAMILIES = {"linear": fit_linear, "ebm": fit_ebm, "mlp": fit_mlp}


# --- Bewertung und PFI -------------------------------------------------------

def evaluate(om, C_hat, C, z, a, s):
    """MSE roh, MSE skalenbereinigt (a + s·ĉ), normierter Regret; dazu die Lösungszeit."""
    t0 = time.perf_counter()
    W, _ = ps.solve(om, C_hat)
    t = time.perf_counter() - t0
    regret = ps.sense(om) * ((W * C).sum(1) - z).sum() / np.abs(z).sum()
    return np.array([((C_hat - C) ** 2).mean(), ((a + s * C_hat - C) ** 2).mean(), regret]), t


def pfi(om, predict, X, C, z, a, s, K, seed):
    """Basiswerte und PFI je Merkmal: Mittel und Standardabweichung der Zunahme über K Permutationen.

    Gleicher seed -> alle Modelle einer Instanz sehen dieselben Permutationen (gepaarter Vergleich).
    """
    base, t_solve = evaluate(om, predict(X), C, z, a, s)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    rows = []
    for j, name in enumerate(FEATURES):
        deltas = []
        for _ in range(K):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            deltas.append(evaluate(om, predict(Xp), C, z, a, s)[0] - base)
        d, sd = np.mean(deltas, 0), np.std(deltas, 0, ddof=1) if K > 1 else np.zeros(3)
        rows.append(dict(feature=name, d_mse=d[0], d_mse_adj=d[1], d_regret=d[2],
                         sd_mse=sd[0], sd_mse_adj=sd[1], sd_regret=sd[2]))
    return base, t_solve, time.perf_counter() - t0, rows


# --- Ein Job: ein Modell (oder die wahre Kostenfunktion) auf einer Instanz ----

def _peak_rss_mb():
    """Höchster Arbeitsspeicher dieses Prozesses bisher in MB (macOS: Bytes, Linux: KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def _job(cfg, size, seed, deg, family, loss, Xtr, Ctr, Xte, Cte, zte):
    cpu0 = time.process_time()
    key = dict(problem=cfg.problem, design=cfg.design, size=size, seed=seed, deg=deg,
               noise=cfg.noise, model=family, loss=loss)
    om = ps.opt_model(cfg.problem, cfg.design, size, seed)
    ps.solve(om, Cte[:1])  # Aufwärmen: der erste Gurobi-Aufruf im Prozess ist deutlich langsamer
    if family == "truth":
        truth = partial(ps.true_cost, problem=cfg.problem, design=cfg.design, size=size,
                           deg=deg, noise=cfg.noise, seed=seed)
        fitted, (a, s) = Fitted(predict=truth), (0.0, 1.0)
    else:
        fitted = FAMILIES[family](om, Xtr, Ctr, loss, seed, cfg)
        a, s = ps.scale_fit(fitted.predict(Xtr), Ctr, shift=cfg.problem == "shortest_path")
        if fitted.explain is not None:  # post hoc auf den Testdaten (MLP: SHAP)
            t0 = time.perf_counter()
            fitted.per_target = fitted.explain(Xte)
            fitted.inherent = fitted.per_target.mean(0)
            fitted.t_explain = time.perf_counter() - t0

    base, t_solve, t_pfi, rows = pfi(om, fitted.predict, Xte, Cte, zte, a, s, cfg.K, seed)
    pred = None if family == "truth" else ((family, loss, seed, deg), fitted.predict(Xte).astype(np.float32))
    model_row = key | dict(mse=base[0], mse_adj=base[1], regret=base[2], scale_a=a, scale_s=s,
                           t_label=fitted.t_label, t_train=fitted.t_train,
                           t_fit=fitted.t_label + fitted.t_train, t_explain=fitted.t_explain,
                           t_solve=t_solve, t_solve_per_instance=t_solve / len(Cte), t_pfi=t_pfi,
                           cpu_s=time.process_time() - cpu0, rss_mb=_peak_rss_mb())
    inherent = fitted.inherent if fitted.inherent is not None else [np.nan] * ps.P
    feature_rows = [key | r | dict(inherent=v) for r, v in zip(rows, inherent)]

    coef_rows, term_rows = [], []
    if fitted.coef is not None or fitted.per_target is not None:
        _, B, _, _ = ps.structure(cfg.problem, cfg.design, size, seed)
        cells = list(product(range(B.shape[0]), range(B.shape[1])))
    if fitted.coef is not None:
        coef_rows = [key | dict(target=i, feature=FEATURES[j], coef=fitted.coef[i, j],
                                coef_init=fitted.coef_init[i, j], intercept=fitted.intercept[i],
                                true_b=B[i, j])
                     for i, j in cells]
    if fitted.per_target is not None:
        term_rows = [key | dict(target=i, feature=FEATURES[j], importance=fitted.per_target[i, j],
                                true_b=B[i, j])
                     for i, j in cells]
    return [model_row], feature_rows, coef_rows, term_rows, pred


def _init_worker():
    torch.set_num_threads(1)


# --- Instanzmerkmale (für den Blick auf auffällige Einzelinstanzen) ----------

def instance_row(cfg, size, seed, deg, Wte):
    """Beschreibung einer Instanz: Struktur von B, Gewichte und Vielfalt der optimalen Testentscheidungen."""
    _, B, weights, caps = ps.structure(cfg.problem, cfg.design, size, seed)
    _, counts = np.unique(Wte.round().astype(int), axis=0, return_counts=True)
    row = dict(problem=cfg.problem, design=cfg.design, size=size, seed=seed, deg=deg,
               n_targets=B.shape[0], n_distinct_opt=len(counts), top_opt_share=counts.max() / len(Wte),
               mean_selected=Wte.sum(1).mean())
    row |= {f"b_{f}": B[:, j].sum() for j, f in enumerate(FEATURES)}  # Kanten/Items je Merkmal
    if weights is not None:
        for k, (w, c) in enumerate(zip(weights, caps)):
            row |= {f"w{k + 1}_mean": w.mean(), f"w{k + 1}_sd": w.std(), f"cap{k + 1}": c}
    return row


# --- Lauf --------------------------------------------------------------------

def hardware():
    """Prozessor, Kerne, Arbeitsspeicher und Paketversionen (für Abschnitt 4.1)."""
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                             text=True, check=True).stdout.strip()
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                 check=True).stdout) / 2**30
    except (OSError, subprocess.CalledProcessError, ValueError):
        cpu, mem = platform.processor(), None
    return dict(cpu=cpu, cores=os.cpu_count(), ram_gb=mem, os=platform.platform(),
                python=platform.python_version(),
                packages={p: version(p) for p in ("torch", "pyepo", "gurobipy", "numpy", "interpret-core")})


def out_dir(cfg, size, root=RESULTS):
    return root / cfg.design / cfg.problem / f"size{size}"


# Tabellen je Instanzgröße und ihre Sortierung (zusätzlich zu seed, deg, model, loss)
TABLES = {"models": [], "features": ["feature"], "coef": ["target", "feature"],
          "terms": ["target", "feature"]}
# Parameter, die Daten, Instanzen und Permutationen festlegen: Beim Ergänzen von Modellen
# müssen sie mit den vorhandenen Ergebnissen übereinstimmen.
DATA_KEYS = ("design", "seeds", "degs", "noise", "n_train", "n_test", "K")


def _check_compatible(cfg, old_meta, target):
    old = old_meta["config"]
    same = lambda v: json.loads(json.dumps(v))  # Tupel und Listen vergleichbar machen
    diff = {k: (old.get(k), getattr(cfg, k)) for k in DATA_KEYS if same(old.get(k)) != same(getattr(cfg, k))}
    if diff:
        raise ValueError(f"{target}: vorhandene Ergebnisse passen nicht zur Konfiguration "
                         f"(vorhanden, neu): {diff}. overwrite=True oder anderen root wählen.")


def _write_csv(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _log(log, line):
    """Zeile mit Zeitstempel an die Logdatei anhängen (log = Pfad oder None)."""
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {line}\n")


def _map(fn, jobs, n_jobs, label, on_result=None, log=None, describe=None):
    """Jobs seriell (n_jobs = 1) oder in parallelen Prozessen abarbeiten, mit Fortschrittsanzeige.

    on_result(job, result) läuft im Hauptprozess direkt nach jedem fertigen Job (z. B. Zwischenstand
    speichern). log: Logdatei, in die je Job eine Fortschrittszeile mit Restzeit und Systemlast
    geht. describe(job, result) liefert dafür eine kurze Beschreibung des Jobs.
    Strg+C bricht ab, ohne auf die noch wartenden Jobs zu warten.
    """
    results, t0 = [], time.perf_counter()

    def done(i, job, res):
        results.append(res)
        if on_result:
            on_result(job, res)
        el = time.perf_counter() - t0
        rest = el / i * (len(jobs) - i)
        eta = (datetime.now() + timedelta(seconds=rest)).strftime("%H:%M")
        line = (f"{label}: {i}/{len(jobs)} Jobs, {el / 60:.1f} min, Rest ~{rest / 60:.0f} min "
                f"(fertig ~{eta}), Last {os.getloadavg()[0]:.1f}")
        print(f"\r{line}", end="", flush=True)
        _log(log, line + (f" | {describe(job, res)}" if describe else ""))

    if n_jobs == 1:
        _init_worker()
        for i, job in enumerate(jobs, 1):
            done(i, job, fn(*job))
    else:
        ex = ProcessPoolExecutor(n_jobs, mp_context=get_context("spawn"), initializer=_init_worker)
        try:
            futures = {ex.submit(fn, *job): job for job in jobs}
            for i, f in enumerate(as_completed(futures), 1):
                done(i, futures[f], f.result())
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            _log(log, f"{label}: abgebrochen nach {len(results)}/{len(jobs)} Jobs")
            raise
        ex.shutdown()
    print(flush=True)
    return results


def pred_path(target, family, loss):
    """Datei mit den Testvorhersagen eines Modells (je Instanz ein Array n_test × d, float32)."""
    return target / f"predictions_{family}_{loss.replace('+', 'plus')}.npz"


def _save_predictions(target, preds):
    """preds: Liste von ((family, loss, seed, deg), Array) oder None; je Modell eine npz-Datei."""
    by_model = {}
    for item in preds:
        if item is not None:
            (fam, loss, seed, deg), P = item
            by_model.setdefault((fam, loss), {})[f"s{seed}_d{deg}"] = P
    for (fam, loss), arrays in by_model.items():
        path = pred_path(target, fam, loss)
        if path.exists():  # nur fehlende Instanzen ergänzen
            arrays = dict(np.load(path)) | arrays
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)


def run(cfg, n_jobs=None, overwrite=False, root=RESULTS):
    """Raster einer Konfiguration abarbeiten; je Instanzgröße ein Ordner mit den CSVs und meta.json.

    Je Instanzgröße werden nur die Modelle gerechnet, die in models.csv noch fehlen. Das dient
    der Wiederaufnahme nach Abbruch und dem nachträglichen Ergänzen, etwa von Variante B zu den
    Ergebnissen von A. Neue Zeilen werden an die vorhandenen Tabellen angehängt, meta.json
    bekommt je Ergänzung einen Eintrag unter "additional_runs". Die Daten-Parameter
    (``DATA_KEYS``) müssen dabei mit den vorhandenen Ergebnissen übereinstimmen.
    overwrite=True verwirft die vorhandenen Ergebnisse der Größe und rechnet alles neu.

    n_jobs = None: alle Kerne bis auf zwei. Die Ergebnisse hängen nicht von n_jobs ab, die
    Laufzeiten schon etwas (parallele Prozesse teilen sich Speicherbandbreite); n_jobs steht
    deshalb in meta.json, zusammen mit CPU-Zeit und Spitzen-Arbeitsspeicher (``compute``).

    Fortschritt: je fertigem Job eine Zeile mit Restzeit und Systemlast in <root>/run.log
    (mitlesen mit ``tail -f results/study/run.log``). Zwischenstand: siehe _jobs.nosync unten.
    """
    log = root / "run.log"
    for fam, _ in cfg.models:
        if fam not in FAMILIES:
            raise ValueError(f"unbekannte Modellfamilie {fam!r}; verfügbar: {list(FAMILIES)}")
    n_jobs = n_jobs or max(1, (os.cpu_count() or 1) - 2)
    models = [tuple(m) for m in cfg.models] + [("truth", "none")]
    for size in cfg.sizes:
        target = out_dir(cfg, size, root)
        old_meta, done = None, set()
        if (target / "models.csv").exists() and not overwrite:
            old_meta = json.loads((target / "meta.json").read_text())
            _check_compatible(cfg, old_meta, target)
            old = pd.read_csv(target / "models.csv")
            done = set(zip(old.model, old.loss))
        todo = [m for m in models if m not in done]
        if not todo:
            print(f"{cfg.problem} size {size}: vorhanden, übersprungen ({target})", flush=True)
            continue
        if done:
            print(f"{cfg.problem} size {size}: ergänze {', '.join(f'{f}:{l}' for f, l in todo)}", flush=True)
        t_start = time.perf_counter()
        label = f"{cfg.design}/{cfg.problem} size {size}"
        jobs, instances = [], []
        for seed, deg in product(cfg.seeds, cfg.degs):
            om = ps.opt_model(cfg.problem, cfg.design, size, seed)
            X, C, _ = ps.make_data(cfg.problem, cfg.design, size, cfg.n_test + cfg.n_train, deg,
                                   cfg.noise, seed)
            Xte, Cte, Xtr, Ctr = X[:cfg.n_test], C[:cfg.n_test], X[cfg.n_test:], C[cfg.n_test:]
            Wte, zte = ps.solve(om, Cte)
            instances.append(instance_row(cfg, size, seed, deg, Wte))
            jobs += [(cfg, size, seed, deg, fam, loss, Xtr, Ctr, Xte, Cte, zte) for fam, loss in todo]

        # Zwischenstand: jeder fertige Job landet sofort als Datei in _jobs.nosync/ (iCloud
        # synchronisiert .nosync-Ordner nicht). Nach einem Abbruch übernimmt der nächste Aufruf
        # diese Jobs und rechnet nur den Rest. Nach dem Schreiben der Tabellen wird der Ordner gelöscht.
        part = target / "_jobs.nosync"
        stamp = json.dumps(dict(config=asdict(replace(cfg, sizes=(size,), models=tuple(todo))),
                                ebm_params=EBM_PARAMS, mlp_params=MLP_PARAMS), sort_keys=True, default=list)
        if overwrite or not (part / "stamp.json").exists() or (part / "stamp.json").read_text() != stamp:
            shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True, exist_ok=True)
        (part / "stamp.json").write_text(stamp)
        job_file = lambda job: part / f"s{job[2]}_d{job[3]}_{job[4]}_{job[5].replace('+', 'plus')}.pkl"
        resumed = [pickle.loads(job_file(j).read_bytes()) for j in jobs if job_file(j).exists()]
        jobs = [j for j in jobs if not job_file(j).exists()]

        def checkpoint(job, res):
            tmp = job_file(job).with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(res))
            tmp.replace(job_file(job))

        def describe(job, res):
            row = res[0][0]
            return (f"{job[4]}:{job[5]} s{job[2]} d{job[3]}: Regret {row['regret']:.4f}, "
                    f"Training {row['t_fit']:.1f} s, PFI {row['t_pfi']:.1f} s, CPU {row['cpu_s']:.1f} s, "
                    f"Speicher {row['rss_mb']:.0f} MB")

        _log(log, f"{label}: Start, {len(jobs)} Jobs ({', '.join(f'{f}:{l}' for f, l in todo)}), "
                  f"{n_jobs} Prozesse" + (f", {len(resumed)} Jobs aus Zwischenstand übernommen" if resumed else ""))
        if resumed:
            print(f"{label}: {len(resumed)} Jobs aus Zwischenstand übernommen", flush=True)
        results = resumed + _map(_job, jobs, n_jobs, label, on_result=checkpoint, log=log, describe=describe)

        order = ["seed", "deg", "model", "loss"]
        target.mkdir(parents=True, exist_ok=True)
        for i, (table, extra) in enumerate(TABLES.items()):
            path = target / f"{table}.csv"
            df = pd.DataFrame([x for r in results for x in r[i]])
            if done and path.exists():
                df = pd.concat([pd.read_csv(path), df], ignore_index=True)
            elif not done:
                path.unlink(missing_ok=True)  # Reste eines früheren Laufs (overwrite)
            if len(df):
                _write_csv(df.sort_values(order + extra), path)
        if not done:
            _write_csv(pd.DataFrame(instances), target / "instances.csv")
            for f in target.glob("predictions_*.npz"):
                f.unlink()  # Reste eines früheren Laufs (overwrite)
        _save_predictions(target, [r[4] for r in results])
        wall = time.perf_counter() - t_start
        rows = [r[0][0] for r in results]
        cpu = sum(r["cpu_s"] for r in rows)
        compute = dict(cpu_time_s=cpu, cpu_time_by_model_s={f"{f}:{l}": sum(r["cpu_s"] for r in rows
                                                                          if (r["model"], r["loss"]) == (f, l))
                                                          for f, l in todo},
                       peak_rss_mb=max(r["rss_mb"] for r in rows), resumed_jobs=len(resumed),
                       utilization=None if resumed else cpu / (wall * n_jobs))  # Anteil der genutzten Prozesse
        run_meta = dict(config=asdict(replace(cfg, sizes=(size,))), models=[list(m) for m in todo],
                        ebm_params=EBM_PARAMS, mlp_params=MLP_PARAMS, n_jobs=n_jobs, wall_time_s=wall,
                        compute=compute, finished=datetime.now().isoformat(timespec="seconds"),
                        hardware=hardware())
        if old_meta:
            old_meta.setdefault("additional_runs", []).append(run_meta)
            run_meta = old_meta
        (target / "meta.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False))
        shutil.rmtree(part, ignore_errors=True)
        msg = (f"{label}: fertig in {wall / 60:.1f} min, CPU {cpu / 3600:.2f} h, "
               f"Spitze {compute['peak_rss_mb']:.0f} MB je Prozess")
        _log(log, msg)
        print(f"{msg} -> {target}", flush=True)


def _cfg_from_meta(c):
    """Config aus dem in meta.json gespeicherten Dictionary (Listen wieder als Tupel)."""
    kw = {k: v for k, v in c.items() if k in Config.__dataclass_fields__}
    kw = {k: tuple(map(tuple, v)) if k == "models" else tuple(v) if isinstance(v, list) else v
          for k, v in kw.items()}
    return Config(**kw)


def _pred_job(cfg, size, seed, deg, family, loss, Xtr, Ctr, Xte, Cte, zte, regret_ref):
    om = ps.opt_model(cfg.problem, cfg.design, size, seed)
    ps.solve(om, Cte[:1])
    fitted = FAMILIES[family](om, Xtr, Ctr, loss, seed, cfg)
    P = fitted.predict(Xte)
    W, _ = ps.solve(om, P)
    regret = ps.sense(om) * ((W * Cte).sum(1) - zte).sum() / np.abs(zte).sum()
    return ((family, loss, seed, deg), P.astype(np.float32)), regret - regret_ref


def cache_predictions(problem, design="pyepo", root=RESULTS, n_jobs=None):
    """Testvorhersagen schon gerechneter Modelle einmalig nachholen (für Läufe vor dem Zwischenspeicher).

    Trainiert jedes Modell ohne PFI neu, mit derselben Konfiguration, denselben Daten und demselben
    Seed, und speichert die Vorhersagen. Zur Kontrolle wird der Regret neu berechnet und mit
    models.csv verglichen; die größte Abweichung wird ausgegeben. Sie ist 0, außer beim
    SPO+-Training auf dem kürzesten Weg: Dort traten beim Nachholen in 3 von 40 Instanzen
    (10×10) Abweichungen bis 0,2 % des Regrets auf, vermutlich weil das LP im Training mehrere
    optimale Lösungen hat und der Löser nicht immer dieselbe liefert. Modelle mit vorhandener
    Vorhersagedatei werden übersprungen.
    """
    n_jobs = n_jobs or max(1, (os.cpu_count() or 1) - 2)
    for size, m in meta(problem, design, root).items():
        cfg = _cfg_from_meta(m["config"])
        target = out_dir(cfg, size, root)
        mdf = pd.read_csv(target / "models.csv")
        todo = [(f, l) for f, l in sorted(set(zip(mdf.model, mdf.loss)))
                if f != "truth" and not pred_path(target, f, l).exists()]
        if not todo:
            print(f"{problem} size {size}: Vorhersagen vorhanden, übersprungen", flush=True)
            continue
        ref = mdf.set_index(["seed", "deg", "model", "loss"]).regret
        jobs = []
        for seed, deg in product(cfg.seeds, cfg.degs):
            om = ps.opt_model(problem, cfg.design, size, seed)
            X, C, _ = ps.make_data(problem, cfg.design, size, cfg.n_test + cfg.n_train, deg, cfg.noise, seed)
            Xte, Cte, Xtr, Ctr = X[:cfg.n_test], C[:cfg.n_test], X[cfg.n_test:], C[cfg.n_test:]
            _, zte = ps.solve(om, Cte)
            jobs += [(cfg, size, seed, deg, f, l, Xtr, Ctr, Xte, Cte, zte, ref[(seed, deg, f, l)]) for f, l in todo]
        t0 = time.perf_counter()
        res = _map(_pred_job, jobs, n_jobs, f"{problem} size {size}: Vorhersagen für {', '.join(f'{f}:{l}' for f, l in todo)}")
        _save_predictions(target, [r[0] for r in res])
        diff = max(abs(r[1]) for r in res)
        print(f"{problem} size {size}: gespeichert in {(time.perf_counter() - t0) / 60:.1f} min; "
              f"größte Abweichung des Regrets von models.csv: {diff:.2e}", flush=True)


@lru_cache(maxsize=None)
def neutral_basis(problem, size):
    """Orthonormalbasis der entscheidungsneutralen Richtungen des Kostenvektors (ohne Skalierung).

    Kürzester Weg: Addiert man zu jeder Kante (u, v) die Differenz π_u − π_v beliebiger Knotenwerte π,
    ändern sich die Kosten aller Wege von s nach t um denselben Betrag π_s − π_t, die optimale
    Entscheidung bleibt gleich. Diese Richtungen bilden den Bildraum von Aᵀ (A = Knoten-Kanten-
    Inzidenzmatrix, Dimension k² − 1) und enthalten die gleiche Verschiebung aller Kanten.
    Rucksack: keine solchen Richtungen (None); neutral ist dort nur die positive Skalierung.
    """
    if problem != "shortest_path":
        return None
    arcs = ps.grid_model(size).arcs
    A = np.zeros((size * size, len(arcs)))
    for e, (u, v) in enumerate(arcs):
        A[u, e], A[v, e] = 1.0, -1.0
    U, sv, _ = np.linalg.svd(A.T, full_matrices=False)
    return U[:, sv > 1e-9]


def _relevant_error(P, T, N):
    """Je Beobachtung: Fehler, der nach der besten entscheidungsneutralen Anpassung von P übrig bleibt.

    min über s ≥ 0 und neutrale Richtungen von ‖T − s·P − neutral‖² / d. Das ist der Teil der
    Abweichung von E[c|x], der die Entscheidung verändern kann.
    """
    if N is not None:
        P, T = P - (P @ N) @ N.T, T - (T @ N) @ N.T
    s = np.maximum((P * T).sum(1) / np.maximum((P * P).sum(1), 1e-12), 0.0)
    return ((T - s[:, None] * P) ** 2).mean(1)


def _rowcorr(A, B):
    """Korrelation je Zeile; NaN, wenn eine Zeile konstant ist."""
    A, B = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (A * B).sum(1) / np.sqrt((A * A).sum(1) * (B * B).sum(1))


def prediction_quality(problem, design="pyepo", root=RESULTS, ref="linear_mse"):
    """Je Instanz und Modell: Wie gut treffen die Testvorhersagen E[c|x], aufgeteilt nach Entscheidungsrelevanz?

    Benötigt die gespeicherten Vorhersagen (``run`` bzw. ``cache_predictions``). Spalten:
    - mse_true: MSE der (wie beim ΔMSE skalenbereinigten) Vorhersage gegenüber E[c|x]
    - err_relevant: Anteil davon, der nach der besten entscheidungsneutralen Anpassung je Beobachtung
      übrig bleibt (``_relevant_error``); nur er kann die Entscheidung verändern
    - err_neutral: mse_true − err_relevant, also Abweichungen, die die Entscheidung nicht berühren
    - rank_corr: mittlere Rangkorrelation von ĉ und E[c|x] über die Kanten bzw. Items einer Beobachtung
      (beim kürzesten Weg nicht invariant gegenüber den neutralen Richtungen, dort nur bedingt aussagekräftig)
    - closer_than_ref: Anteil der Beobachtungen, in denen das Modell näher an E[c|x] liegt als ref
    - gain_top10: Anteil der MSE-Verbesserung gegenüber ref, der auf die 10 % Beobachtungen mit den
      höchsten wahren Kosten entfällt (nur sinnvoll, wenn das Modell insgesamt besser ist als ref)
    """
    mt = load(problem, "models", design, root)
    rows = []
    for size, m in meta(problem, design, root).items():
        cfg = _cfg_from_meta(m["config"])
        target = out_dir(cfg, size, root)
        names = sorted({(f, l) for f, l in zip(mt.model, mt.loss) if f != "truth"})
        files = {(f, l): np.load(pred_path(target, f, l)) for f, l in names if pred_path(target, f, l).exists()}
        if not files:
            continue
        N = neutral_basis(problem, size)
        scale = mt[mt["size"] == size].set_index(["seed", "deg", "model", "loss"])[["scale_a", "scale_s"]]
        for seed, deg in product(cfg.seeds, cfg.degs):
            X, _, _ = ps.make_data(problem, cfg.design, size, cfg.n_test + cfg.n_train, deg, cfg.noise, seed)
            T = ps.true_cost(X[:cfg.n_test], problem=problem, design=cfg.design, size=size, deg=deg,
                             noise=cfg.noise, seed=seed)
            top = T.mean(1) >= np.quantile(T.mean(1), 0.9)
            err = {}
            for (f, l), z in files.items():
                P = z[f"s{seed}_d{deg}"].astype(np.float64)
                a, s = scale.loc[(seed, deg, f, l)]
                err[f"{f}_{l}"] = (((a + s * P - T) ** 2).mean(1), _relevant_error(P, T, N), P)
            for name, (tot, rel, P) in err.items():
                row = dict(size=size, seed=seed, deg=deg, name=name, mse_true=tot.mean(), err_relevant=rel.mean(),
                           err_neutral=tot.mean() - rel.mean(),
                           rank_corr=np.nanmean(_rowcorr(rankdata(P, axis=1), rankdata(T, axis=1))))
                if ref in err and name != ref:
                    gain = err[ref][0] - tot
                    row |= dict(closer_than_ref=(gain > 0).mean(),
                                gain_top10=gain[top].sum() / gain.sum() if gain.sum() > 0 else np.nan)
                rows.append(row)
    return pd.DataFrame(rows)


def prediction_summary(pq, by=("size", "deg")):
    """Mittel über die Seeds je Gruppe und Modell."""
    cols = [c for c in ["mse_true", "err_relevant", "err_neutral", "rank_corr", "closer_than_ref", "gain_top10"] if c in pq]
    return pq.groupby([*by, "name"])[cols].mean()


def _plain_log_labels(ax):
    """Logarithmische y-Achse mit Dezimalzahlen statt Zehnerpotenzen beschriften (nach dem Zeichnen aufrufen)."""
    lo, hi = ax.get_ylim()
    narrow = np.log10(hi / lo) < 1  # weniger als eine Dekade: alle Zwischenstriche beschriften
    def minor(y, _):
        mant = round(y / 10 ** np.floor(np.log10(y)))
        return f"{y:g}" if narrow or mant in (2, 5) else ""
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(plt.FuncFormatter(minor))


def plot_relative(problem, pq, ref="linear_mse", design="pyepo", root=RESULTS):
    """MSE ggü. E[c|x], entscheidungsrelevanter Fehler und Regret jedes Modells relativ zu ref, über deg.

    Je Instanz das Verhältnis Modell / ref, gemittelt über Seeds und Größen (95-%-KI). Werte unter 1:
    besser als ref. Logarithmische Achse, weil die Verhältnisse bei SPO+ weit streuen.
    """
    m = load(problem, "models", design, root)[["size", "seed", "deg", "name", "regret"]]
    d = pq.merge(m, on=["size", "seed", "deg", "name"])
    keys = ["size", "seed", "deg"]
    panels = [("mse_true", "MSE ggü. E[c|x]"), ("err_relevant", "entscheidungsrelevanter Fehler"), ("regret", "Regret")]
    base = d[d.name == ref].set_index(keys)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, (col, title) in zip(axes, panels):
        for name, g in d[d.name != ref].groupby("name"):
            r = (g.set_index(keys)[col] / base[col]).rename("r").reset_index()
            s = r.groupby("deg").r.agg(["mean", ps.ci95])
            ax.errorbar(s.index, s["mean"], yerr=s["ci95"], marker="o", capsize=3,
                        color=COLORS.get(name), label=NAMES.get(name, name))
        ax.axhline(1, color="black", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_title(f"{title} / {NAMES.get(ref, ref)}", fontsize=10)
        ax.set_xlabel("deg")
        ax.set_xticks(sorted(d.deg.unique()))
        ax.grid(alpha=0.3, which="both")
        _plain_log_labels(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{design} / {problem}: relativ zu {NAMES.get(ref, ref)} (unter 1 = besser), Mittel über Seeds und Größen", fontsize=10)
    fig.tight_layout()
    return fig


# --- Laden und Auswertung ------------------------------------------------------

NAMES = {"linear_mse": "lin. Regression, MSE", "linear_spo+": "lin. Regression, SPO+", "ebm_mse": "EBM, MSE",
         "mlp_mse": "MLP, MSE", "mlp_spo+": "MLP, SPO+", "truth": "wahre Kosten"}
COLORS = {"linear_mse": ps.COLORS["mse"], "linear_spo+": ps.COLORS["spo+"], "ebm_mse": "#2e9e6b",
          "mlp_mse": "#7b4fc9", "mlp_spo+": "#c43b7c", "truth": ps.COLORS["oracle"]}
PAIRS = [("linear_mse", "linear_spo+"), ("mlp_mse", "mlp_spo+")]  # gleiche Familie, verschiedene Trainingsziele


def load(problem, table="models", design="pyepo", root=RESULTS, models=None):
    """Eine Tabelle (models | features | coef | terms | instances) über alle Instanzgrößen eines Problems.

    Spalte ``name`` = Familie und Trainingsziel (z. B. "linear_spo+") bzw. "truth".
    models: nur diese Modelle (Namen wie "ebm_mse"); die wahren Kosten bleiben immer dabei.
    Die Notebooks der Varianten zeigen so nur ihre eigenen Modelle, auch wenn die Tabellen mehr enthalten.
    """
    files = sorted((root / design / problem).glob(f"size*/{table}.csv"))
    if not files:
        raise FileNotFoundError(f"keine Ergebnisse unter {root / design / problem}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "model" in df:
        df["name"] = np.where(df.model == "truth", "truth", df.model + "_" + df.loss)
        if models is not None:
            df = df[df.name.isin(list(models) + ["truth"])].reset_index(drop=True)
    return df


def meta(problem, design="pyepo", root=RESULTS):
    """meta.json je Instanzgröße (Konfiguration, Laufzeit, Hardware)."""
    return {int(f.parent.name[4:]): json.loads(f.read_text())
            for f in sorted((root / design / problem).glob("size*/meta.json"))}


def _mean_ci(s):
    return f"{s.mean():.4f} ± {ps.ci95(s):.4f}"


def performance(problem, design="pyepo", root=RESULTS, metrics=("regret", "mse_adj"), models=None):
    """Güte je Instanzgröße, deg und Modell: Mittel ± 95-%-KI über die Seeds."""
    m = load(problem, "models", design, root, models)
    t = m.groupby(["size", "deg", "name"])[list(metrics)].agg(_mean_ci)
    return t.unstack("name")


def plot_regret(problem, design="pyepo", root=RESULTS, metric="regret", ylabel="normierter Regret", models=None):
    """Regret über deg, je Instanzgröße ein Feld; Linien je Modell mit 95-%-KI über die Seeds."""
    m = load(problem, "models", design, root, models)
    sizes = sorted(m["size"].unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.5 * len(sizes), 3.5), sharey=True, squeeze=False)
    for ax, size in zip(axes[0], sizes):
        for name, g in m[m["size"] == size].groupby("name"):
            s = g.groupby("deg")[metric].agg(["mean", ps.ci95])
            ax.errorbar(s.index, s["mean"], yerr=s["ci95"], label=NAMES.get(name, name),
                        color=COLORS.get(name), marker="o", capsize=3, ls="--" if name == "truth" else "-")
        ax.set_title(f"{design} / {problem}, Größe {size}", fontsize=10)
        ax.set_xlabel("deg")
        ax.set_xticks(sorted(m.deg.unique()))
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def runtimes(problem, design="pyepo", root=RESULTS, models=None):
    """Mittlere Laufzeiten in Sekunden je Instanzgröße und Modell (ohne wahre Kosten)."""
    m = load(problem, "models", design, root, models)
    cols = [c for c in ["t_label", "t_train", "t_fit", "t_explain", "t_solve", "t_solve_per_instance", "t_pfi",
                        "cpu_s", "rss_mb"] if c in m]  # t_explain, cpu_s, rss_mb erst seit Variante C
    return m[m.name != "truth"].groupby(["size", "name"])[cols].mean()


def plot_instance_pfi(problem, size, seed, deg, design="pyepo", root=RESULTS, names=None):
    """Eine Instanz im Detail: PFI (ΔMSE skalenbereinigt, ΔRegret) und modellinhärente Wichtigkeit je Merkmal.

    Die modellinhärente Wichtigkeit (Koeffizienten bzw. EBM) hat je Modell eine eigene Skala und
    wird deshalb als Anteil gezeigt (Summe über die Merkmale = 1). names: Auswahl der Modelle.
    """
    f = load(problem, "features", design, root)
    f = f[(f["size"] == size) & (f.seed == seed) & (f.deg == deg)].copy()
    f["inherent"] = f.inherent / f.groupby("name").inherent.transform("sum")
    panels = [("d_mse_adj", "ΔMSE (skalenbereinigt)"), ("d_regret", "ΔRegret"),
              ("inherent", "modellinhärent bzw. SHAP (Anteil)")]
    names = [n for n in NAMES if n in set(f.name) and (names is None or n in names)]
    xs, width = np.arange(len(FEATURES)), 0.8 / len(names)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3))
    for ax, (col, title) in zip(axes, panels):
        for i, name in enumerate(names):
            g = f[f.name == name].set_index("feature").loc[FEATURES]
            if g[col].notna().all():
                err = g.get("sd_" + col[2:]) if col.startswith("d_") else None
                ax.bar(xs + (i - (len(names) - 1) / 2) * width, g[col], width, yerr=err, capsize=2,
                       color=COLORS.get(name), label=NAMES.get(name, name))
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(xs, FEATURES)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{design} / {problem}, Größe {size}, Seed {seed}, deg {deg} (Fehlerbalken: Sd über Permutationen)", fontsize=10)
    fig.tight_layout()
    return fig


def _top_rank(a, b):
    """Rang (0 = ebenfalls am wichtigsten) des nach a wichtigsten Merkmals in der Rangfolge nach b."""
    order = np.argsort(-np.asarray(b, dtype=float))
    return int(np.flatnonzero(order == np.argmax(np.asarray(a, dtype=float)))[0])


def _tau(a, b):
    return stats.kendalltau(a, b).statistic


def agreement(problem, design="pyepo", root=RESULTS, models=None):
    """Je Instanz: Wie stark stimmen zwei Rangfolgen der Merkmale überein?

    Vergleiche (Spalte ``vergleich``):
    - "ΔMSE vs. ΔRegret": zwei Maße am selben Modell (geht für jedes Modell, auch nur-MSE-Varianten)
    - "modellinhärent vs. ΔMSE" bzw. "SHAP vs. ΔMSE" (MLP): gibt die PFI die modellspezifische
      Wichtigkeit wieder (Koeffizienten, EBM-Formfunktionen bzw. SHAP)?
    - "modellinhärent vs. ΔRegret" bzw. "SHAP vs. ΔRegret": zeigt die modellspezifische Wichtigkeit,
      was für die Entscheidung dieses Modells relevant ist?
    - "MSE vs. SPO+ (…)": zwei Modelle, gleiches Maß (nur wo beide Trainingsziele vorliegen)
    - "Modell vs. wahre Kosten (ΔRegret)": trifft das Modell die tatsächliche Entscheidungsrelevanz?
    Kennzahlen: top_rank = Rang des wichtigsten Merkmals der ersten Rangfolge in der zweiten
    (0 = gleiches Top-Merkmal; Vorschlag von Herrn Zähringer), tau = Kendalls τ beider Rangfolgen
    (im Paper nicht verwendet, da die Merkmale im PyEPO-Generator fast gleich wichtig sind).
    models: nur diese Modelle (Namen wie "ebm_mse"); die wahren Kosten bleiben immer dabei.
    """
    f = load(problem, "features", design, root)
    if models is not None:
        f = f[f.name.isin(list(models) + ["truth"])]
    keys = ["size", "seed", "deg"]
    rows = []

    def add(k, vergleich, modell, a, b):
        rows.append(dict(zip(keys, k)) | dict(vergleich=vergleich, modell=modell,
                                              top_rank=_top_rank(a, b), tau=_tau(a, b)))

    for k, g in f.groupby(keys):
        w = {n: d.set_index("feature").loc[FEATURES] for n, d in g.groupby("name")}
        for n, d in w.items():
            add(k, "ΔMSE vs. ΔRegret", n, d.d_mse_adj, d.d_regret)
            if d.inherent.notna().all():
                inh = _inherent_label(n)
                add(k, f"{inh} vs. ΔMSE", n, d.inherent, d.d_mse_adj)
                add(k, f"{inh} vs. ΔRegret", n, d.inherent, d.d_regret)
            if n != "truth" and "truth" in w:
                add(k, "Modell vs. wahre Kosten (ΔRegret)", n, d.d_regret, w["truth"].d_regret)
        for a, b in PAIRS:
            if a in w and b in w:
                inh = "Koeffizienten" if a.startswith("linear") else _inherent_label(a)
                for col, lab in [("d_mse_adj", "ΔMSE"), ("d_regret", "ΔRegret"), ("inherent", inh)]:
                    add(k, f"MSE vs. SPO+ ({lab})", f"{a} / {b}", w[a][col], w[b][col])
    return pd.DataFrame(rows)


def _inherent_label(name):
    return "SHAP" if name.startswith("mlp") else "modellinhärent"


def explanation_check(problem, design="pyepo", root=RESULTS, models=None):
    """Welche Erklärung eines Modells trifft die wahre Relevanz? (SHAP bzw. modellinhärent vs. PFI)

    Je Instanz und Modell drei Rangfolgen der Merkmale (Spalte ``erklaerung``): modellspezifisch
    (SHAP beim MLP, Koeffizienten bzw. Formfunktionen sonst), PFI ΔMSE und PFI ΔRegret. Jede wird
    mit zwei Referenzen der wahren Kostenfunktion E[c|x] verglichen (Spalte ``referenz``):
    ΔMSE der wahren Kosten (Relevanz für die Vorhersage) und ΔRegret der wahren Kosten (Relevanz für
    die Entscheidung). Kennzahl top_rank wie bei ``agreement``.
    """
    f = load(problem, "features", design, root)
    if models is not None:
        f = f[f.name.isin(list(models) + ["truth"])]
    keys = ["size", "seed", "deg"]
    rows = []
    for k, g in f.groupby(keys):
        w = {n: d.set_index("feature").loc[FEATURES] for n, d in g.groupby("name")}
        if "truth" not in w:
            continue
        refs = {"wahre Kosten ΔMSE": w["truth"].d_mse_adj, "wahre Kosten ΔRegret": w["truth"].d_regret}
        for n, d in w.items():
            if n == "truth":
                continue
            expl = {"PFI ΔMSE": d.d_mse_adj, "PFI ΔRegret": d.d_regret}
            if d.inherent.notna().all():
                expl = {_inherent_label(n): d.inherent} | expl
            for e, a in expl.items():
                for r, b in refs.items():
                    rows.append(dict(zip(keys, k)) | dict(modell=n, erklaerung=e, referenz=r,
                                                          top_rank=_top_rank(a, b)))
    return pd.DataFrame(rows)


def explanation_summary(ex, by=()):
    """Anteil gleicher Top-Merkmale (top_same) je Modell, Erklärung und Referenz, gemittelt über Instanzen."""
    g = ex.assign(top_same=ex.top_rank == 0).groupby(["modell", "erklaerung", "referenz", *by])
    return g.agg(top_same=("top_same", "mean"), top_rank=("top_rank", "mean")).round(2)


def agreement_summary(agr, by=("size", "deg")):
    """Mittel über die Seeds: Anteil gleicher Top-Merkmale, mittlerer top_rank, mittleres τ."""
    g = agr.assign(top_same=agr.top_rank == 0).groupby(["vergleich", "modell", *by])
    return g.agg(top_same=("top_same", "mean"), top_rank=("top_rank", "mean"), tau=("tau", "mean")).round(2)


def coef_check(problem, design="pyepo", root=RESULTS):
    """Lineare Modelle je Instanz: Korrelation der Gewichte mit dem wahren B und mit ihren Startwerten.

    Hohe Korrelation mit den Startwerten heißt: Das Training hat die Gewichte kaum bewegt
    (beim Shortest Path unter SPO+ in den entscheidungsneutralen Richtungen erwartet).
    """
    c = load(problem, "coef", design, root)
    rows = []
    for k, g in c.groupby(["size", "deg", "seed", "name"]):
        rows.append(dict(zip(["size", "deg", "seed", "name"], k),
                         corr_true_b=np.corrcoef(g.coef, g.true_b)[0, 1],
                         corr_init=np.corrcoef(g.coef, g.coef_init)[0, 1],
                         rel_change=np.linalg.norm(g.coef - g.coef_init) / np.linalg.norm(g.coef_init)))
    return pd.DataFrame(rows).groupby(["size", "deg", "name"])[["corr_true_b", "corr_init", "rel_change"]].mean().round(3)


def term_check(problem, design="pyepo", root=RESULTS, models=None):
    """EBM und MLP je Instanz: Trifft die Wichtigkeit je Ausgang (Formfunktion bzw. SHAP) die wahre Struktur B?

    In beiden Generatoren hängen die Kosten c_e nur von den Merkmalen mit B[e, j] = 1 ab.
    - share_true: Anteil der Wichtigkeit, der auf diese Merkmale fällt (1 = nur auf ihnen)
    - share_b: Anteil der Einsen in B, also der Wert von share_true bei gleichmäßig verteilter Wichtigkeit
    - corr_true_b: Korrelation der Wichtigkeit je Ausgang und Merkmal mit B (wie bei ``coef_check``)
    """
    t = load(problem, "terms", design, root, models)
    keys = ["size", "deg", "seed", "name"]
    rows = [dict(zip(keys, k), share_true=g.importance[g.true_b == 1].sum() / g.importance.sum(),
                 share_b=g.true_b.mean(), corr_true_b=np.corrcoef(g.importance, g.true_b)[0, 1])
            for k, g in t.groupby(keys)]
    return pd.DataFrame(rows).groupby(keys[:2] + ["name"])[["share_true", "share_b", "corr_true_b"]].mean().round(3)


def fit_instance(problem, size, seed, deg, family="ebm", loss="mse", cfg=None):
    """Ein Modell auf einer Instanz neu trainieren, mit denselben Daten wie im Lauf.

    Gibt (Fitted, X_train) zurück, z. B. für die Formfunktionen der EBM (``Fitted.model``).
    """
    cfg = cfg or Config(problem=problem)
    om = ps.opt_model(problem, cfg.design, size, seed)
    X, _C, _ = ps.make_data(problem, cfg.design, size, cfg.n_test + cfg.n_train, deg, cfg.noise, seed)
    Xtr, Ctr = X[cfg.n_test:], _C[cfg.n_test:]
    return FAMILIES[family](om, Xtr, Ctr, loss, seed, cfg), Xtr


def plot_ebm_shapes(problem, size, seed, deg, targets=(0, 1, 2), cfg=None):
    """Formfunktionen der EBM für einige Ausgänge einer Instanz: Beitrag f_ej(x_j) je Merkmal.

    Durchgezogen: Das Merkmal wirkt laut B auf diesen Ausgang, gestrichelt: wirkt nicht (die
    Formfunktion sollte dann nahe null liegen). Trainiert das Modell dafür neu (``fit_instance``).
    """
    cfg = cfg or Config(problem=problem)
    fitted, Xtr = fit_instance(problem, size, seed, deg, "ebm", "mse", cfg)
    _, B, _, _ = ps.structure(problem, cfg.design, size, seed)
    fig, axes = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 3.3), sharey=True, squeeze=False)
    for ax, e in zip(axes[0], targets):
        T = fitted.model[e].eval_terms(Xtr)  # n × p, Beitrag jedes Merkmals zur Vorhersage
        for j, name in enumerate(FEATURES):
            o = np.argsort(Xtr[:, j])
            ax.plot(Xtr[o, j], T[o, j], color=plt.cm.tab10(j), ls="-" if B[e, j] else "--", lw=1.2, label=name)
        active = ", ".join(n for j, n in enumerate(FEATURES) if B[e, j]) or "keins"
        ax.set_title(f"Ausgang {e}, laut B wirken: {active}", fontsize=9)
        ax.set_xlabel("Merkmalswert")
        ax.axhline(0, color="black", lw=0.6)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Beitrag zur Vorhersage")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"EBM-Formfunktionen: {cfg.design} / {problem}, Größe {size}, Seed {seed}, deg {deg}", fontsize=10)
    fig.tight_layout()
    return fig


def plot_shap_dependence(problem, size, seed, deg, targets=(0, 1, 2), cfg=None, n=500):
    """SHAP-Werte des MLP für einige Ausgänge einer Instanz: φ_ej gegen x_j, je Trainingsziel eine Zeile.

    Gegenstück zu den Formfunktionen der EBM. Farbig: Das Merkmal wirkt laut B auf diesen Ausgang,
    grau: wirkt nicht (die SHAP-Werte sollten dann nahe null liegen). Streuung bei gleichem x_j
    entsteht durch Wechselwirkungen mit anderen Merkmalen. Trainiert beide MLPs dafür neu
    (``fit_instance``) und erklärt n Testbeobachtungen.
    """
    cfg = cfg or Config(problem=problem)
    _, B, _, _ = ps.structure(problem, cfg.design, size, seed)
    X, _, _ = ps.make_data(problem, cfg.design, size, cfg.n_test + cfg.n_train, deg, cfg.noise, seed)
    Xe = X[:min(n, cfg.n_test)]
    losses = ["mse", "spo+"]
    fig, axes = plt.subplots(len(losses), len(targets), figsize=(4.2 * len(targets), 3.1 * len(losses)),
                             squeeze=False)
    for row, loss in zip(axes, losses):
        fitted, Xtr = fit_instance(problem, size, seed, deg, "mlp", loss, cfg)
        phi = shap_values(fitted.predict, Xe, shap_background(Xtr, seed))  # n × d × p
        for ax, e in zip(row, targets):
            for j, name in enumerate(FEATURES):
                ax.scatter(Xe[:, j], phi[:, e, j], s=4, alpha=0.5, label=name if B[e, j] else f"{name} (wirkt nicht)",
                           color=plt.cm.tab10(j) if B[e, j] else "0.75", zorder=2 if B[e, j] else 1)
            active = ", ".join(nm for j, nm in enumerate(FEATURES) if B[e, j]) or "keins"
            ax.set_title(f"{NAMES['mlp_' + loss]}: Ausgang {e}, laut B wirken: {active}", fontsize=8.5)
            ax.axhline(0, color="black", lw=0.6)
            ax.grid(alpha=0.3)
        row[0].set_ylabel("SHAP-Wert")
        row[0].legend(frameon=False, fontsize=7, markerscale=3)
    for ax in axes[-1]:
        ax.set_xlabel("Merkmalswert")
    fig.suptitle(f"SHAP-Werte des MLP: {cfg.design} / {problem}, Größe {size}, Seed {seed}, deg {deg}", fontsize=10)
    fig.tight_layout()
    return fig


def instance_table(problem, design="pyepo", root=RESULTS, models=None):
    """Ergebnistabelle je Problem: Zeilen = Instanzen (size, seed, deg), Spalten = Güte, Laufzeit, Top-Merkmale.

    Je Modell das Merkmal mit dem größten ΔMSE (skalenbereinigt) und mit dem größten ΔRegret.
    """
    keys = ["size", "seed", "deg"]
    m = load(problem, "models", design, root, models)
    perf = m.pivot_table(index=keys, columns="name", values=["regret", "mse_adj", "t_fit", "t_solve"])
    f = load(problem, "features", design, root, models)
    top = f.loc[f.groupby(keys + ["name"]).d_mse_adj.idxmax()].set_index(keys + ["name"]).feature
    top_r = f.loc[f.groupby(keys + ["name"]).d_regret.idxmax()].set_index(keys + ["name"]).feature
    tops = pd.concat({"top_d_mse_adj": top.unstack("name"), "top_d_regret": top_r.unstack("name")}, axis=1)
    return perf.join(tops)


# --- Kommandozeile -------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--problem", choices=list(DEFAULT_SIZES), nargs="+", required=True,
                    help="ein oder mehrere Probleme, nacheinander gerechnet")
    ap.add_argument("--design", choices=["pyepo", "planted"], nargs="+", default=["pyepo"],
                    help="Generator(en): pyepo (Standard) und/oder planted (eigener Generator aus der Vorstudie)")
    ap.add_argument("--sizes", type=int, nargs="+", help="Instanzgrößen (Standard: SP 5 10, KS 16 32)")
    ap.add_argument("--seeds", type=int, default=10, help="Anzahl Seeds je Instanzgröße (0, 1, …)")
    ap.add_argument("--degs", type=int, nargs="+", help="Polynomgrade (Standard: 1 2 4 6)")
    ap.add_argument("--models", nargs="+", metavar="FAMILIE:VERLUST",
                    help="Modelle, z. B. ebm:mse mlp:mse mlp:spo+ (Standard: linear:mse linear:spo+); "
                         "vorhandene Modelle werden übersprungen")
    ap.add_argument("--n-jobs", type=int, help="parallele Prozesse (Standard: Kerne − 2)")
    ap.add_argument("--quick", action="store_true", help="Funktionstest mit Mini-Raster, schreibt nach results/study_quick")
    ap.add_argument("--overwrite", action="store_true", help="vorhandene Ergebnisse neu berechnen")
    args = ap.parse_args()

    if args.sizes and len(args.problem) > 1:
        ap.error("--sizes gilt für alle Probleme; mit --sizes nur ein Problem angeben")
    kw = dict(seeds=tuple(range(args.seeds)))
    if args.sizes:
        kw["sizes"] = tuple(args.sizes)
    if args.degs:
        kw["degs"] = tuple(args.degs)
    if args.models:
        kw["models"] = tuple(tuple(m.split(":")) for m in args.models)
    root = RESULTS
    if args.quick:
        kw |= QUICK
        root = QUICK_RESULTS
    for design in args.design:
        for problem in args.problem:
            run(Config(problem=problem, design=design, **kw), n_jobs=args.n_jobs,
                overwrite=args.overwrite or args.quick, root=root)


if __name__ == "__main__":
    main()
