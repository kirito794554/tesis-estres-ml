from io import BytesIO
import plotly.graph_objects as go
from matplotlib.figure import Figure
from .entrada import NIVELES

COLORES = ["#20ad75", "#efb42e", "#e25454"]


def barras(dist, mes=None):
    fig = go.Figure()
    if mes is None:
        fig.add_bar(x=NIVELES, y=dist.Registros, marker_color=COLORES,
                    text=[f"{n} ({p:.1f} %)" for n, p in zip(dist.Registros, dist.Porcentaje)],
                    textposition="outside", cliponaxis=False)
        fig.update_yaxes(title="Registros", range=[0, dist.Registros.max()*1.2])
    else:
        for nivel, color in zip(NIVELES, COLORES):
            fig.add_bar(name=nivel, x=mes.index, y=mes[nivel+" %"], marker_color=color,
                        texttemplate="%{y:.1f} %", textposition="outside", cliponaxis=False)
        fig.update_yaxes(title="Registros (%)", range=[0, 108])
    fig.update_layout(height=350, margin=dict(t=25, b=30), barmode="group")
    return fig


def normalizar(m):
    return m.div(m.sum(axis=1).replace(0, float("nan")), axis=0)*100


def imagen(m, nombre, origen, porcentaje=False):
    t = normalizar(m) if porcentaje else m
    fig = Figure(figsize=(6.4, 5.2), dpi=190, facecolor="white")
    ax = fig.add_axes([.17, .19, .62, .64])
    limite = 100 if porcentaje else max(1, t.values.max())
    im = ax.imshow(t.values, cmap="Blues", vmin=0, vmax=limite)
    fig.colorbar(im, cax=fig.add_axes([.81, .19, .025, .64]))
    ax.set_xticks(range(3), NIVELES)
    ax.set_yticks(range(3), NIVELES)
    ax.set_xlabel("Nivel predicho", labelpad=8)
    ax.set_ylabel("Nivel observado", labelpad=8)
    for i in range(3):
        for j in range(3):
            valor = t.iloc[i, j]
            texto = f"{valor:.1f} %" if porcentaje else str(int(valor))
            ax.text(j, i, texto, ha="center", va="center", fontsize=13, weight="bold",
                    color="white" if valor > .55*limite else "#102d4c")
    unidad = "Porcentaje por fila" if porcentaje else "Número de casos"
    fig.suptitle(f"Matriz de confusión · {unidad}", weight="bold", color="#102d4c", y=.965)
    fig.text(.5, .88, f"{nombre}  ·  Prueba reservada (n = {m.values.sum()})", ha="center")
    fig.text(.5, .035, f"{origen}  ·  SISCO SV-21  ·  Baremo normativo", ha="center", color="#46596a")
    salida = BytesIO()
    fig.savefig(salida, format="png")
    return salida.getvalue()
