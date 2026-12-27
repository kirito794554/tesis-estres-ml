import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix, balanced_accuracy_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from .entrada import NIVELES
from .entrenamiento import crear_modelos, crear_pipeline, VARIABLES_NUMERICAS, SEMILLA


def ajustar(z, cats, progreso=lambda i, n: None):
    X = z[VARIABLES_NUMERICAS + cats]
    y = z.nivel
    if y.value_counts().reindex(NIVELES, fill_value=0).min() < 7:
        raise ValueError("Se exigen al menos siete casos por nivel para dividir y validar en cinco pliegues.")
    a, b, u, v = train_test_split(X, y, stratify=y, test_size=.2, random_state=SEMILLA)
    if u.value_counts().min() < 5 or v.nunique() != 3:
        raise ValueError("Faltan clases en entrenamiento o prueba.")
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    filas, detalle, candidatos = [], [], {}
    for i, (nombre, estimador) in enumerate(crear_modelos().items()):
        progreso(i, nombre)
        pipe = crear_pipeline(estimador, cats)
        res = cross_validate(pipe, a, u, cv=cv, error_score="raise",
                             scoring=["f1_macro", "balanced_accuracy", "roc_auc_ovr"])
        t = pd.DataFrame({k[5:]: w for k, w in res.items() if k.startswith("test_")})
        if not np.isfinite(t.values).all():
            raise ValueError("Métricas no finitas: " + nombre)
        detalle.append(t.assign(modelo=nombre, pliegue=range(1, 6)))
        filas.append(dict(modelo=nombre, **t.mean().to_dict(), DE_F1=t.f1_macro.std()))
        candidatos[nombre] = pipe
    tabla = pd.DataFrame(filas).sort_values("f1_macro", ascending=False, kind="stable")
    mejor = tabla.iloc[0].modelo
    progreso(8, "Evaluación final y permutación")
    modelo = candidatos[mejor].fit(a, u)
    pred = np.asarray(modelo.predict(b)).ravel()
    base = DummyClassifier(strategy="most_frequent").fit(a, u)
    prueba = []
    for nombre, m in [(mejor, modelo), ("Referencia mayoritaria", base)]:
        p = np.asarray(m.predict(b)).ravel()
        prueba.append(dict(modelo=nombre, exactitud=(v == p).mean(),
                           balanced_accuracy=balanced_accuracy_score(v, p),
                           f1_macro=f1_score(v, p, average="macro"),
                           roc_auc_ovr=roc_auc_score(v, m.predict_proba(b), multi_class="ovr", labels=m.classes_)))
    imp = permutation_importance(modelo, b, v, scoring="f1_macro", n_repeats=10, random_state=SEMILLA)
    tablas = {
        "validacion": tabla,
        "pliegues": pd.concat(detalle, ignore_index=True),
        "prueba": pd.DataFrame(prueba),
        "clasificacion": pd.DataFrame(classification_report(v, pred, labels=NIVELES, output_dict=True, zero_division=0)).T.loc[NIVELES],
        "matriz": pd.DataFrame(confusion_matrix(v, pred, labels=NIVELES), index=NIVELES, columns=NIVELES),
        "permutacion": pd.DataFrame({"Caída F1": imp.importances_mean, "DE": imp.importances_std}, index=X.columns).sort_values("Caída F1", ascending=False),
    }
    return tablas, (modelo, a, b, cats)


def explicar(modelo, a, b, cats):
    """SHAP en probabilidades, con una característica por variable original."""
    import shap
    mapas = {c: list(pd.unique(pd.concat([a[c], b[c]]))) for c in cats}

    def codificar(df):
        t = df.copy()
        for c in cats:
            t[c] = pd.Categorical(t[c], categories=mapas[c]).codes
        return t.to_numpy(dtype=float)

    def predecir(arr):
        t = pd.DataFrame(arr, columns=a.columns)
        for c in cats:
            t[c] = np.asarray(mapas[c])[t[c].astype(int)]
        return modelo.predict_proba(t)

    fondo = codificar(a.sample(min(24, len(a)), random_state=SEMILLA))
    muestra = codificar(b.sample(min(20, len(b)), random_state=SEMILLA))
    exp = shap.PermutationExplainer(predecir, fondo, seed=SEMILLA)
    valores = exp(muestra, max_evals=5*(2*a.shape[1]+1), silent=True)
    np.testing.assert_allclose(valores.base_values + valores.values.sum(axis=1), predecir(muestra), atol=1e-5)
    tabla = pd.DataFrame(np.abs(valores.values).mean(axis=0), index=a.columns, columns=modelo.classes_)
    return tabla[NIVELES].assign(Media=tabla.mean(axis=1)).sort_values("Media", ascending=False)
