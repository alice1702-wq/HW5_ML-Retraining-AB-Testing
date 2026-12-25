"""Графики по фактическим результатам HTTP A/B и PSI."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.config import REPORT_DIR
def generate(result):
    metrics=result["metrics"]
    keys=["accuracy","precision","recall","f1","roc_auc"]
    fig,ax=plt.subplots(figsize=(8,4))
    x=np.arange(len(keys)); w=.35
    for i,g in enumerate(("A","B")):
        bars=ax.bar(x+(i-.5)*w,[metrics[g][k] for k in keys],w,label=g)
        ax.bar_label(bars,fmt="%.3f",fontsize=9)
    ax.set_xticks(x,keys); ax.set_ylim(0,1.08); ax.legend(); ax.grid(axis="y",alpha=.2)
    fig.tight_layout(); fig.savefig(REPORT_DIR/"ab_metrics.png",dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.8))
    for ax,g in zip(axes,("A","B")):
        mat=np.array(metrics[g]["confusion_matrix"])
        ax.imshow(mat,cmap="Blues",vmin=0); ax.set_title(f"Модель {g}")
        ax.set_xticks([0,1]);ax.set_yticks([0,1]);ax.set_xlabel("Прогноз");ax.set_ylabel("Факт")
        for i in range(2):
            for j in range(2): ax.text(j,i,str(mat[i,j]),ha="center",va="center")
    fig.tight_layout();fig.savefig(REPORT_DIR/"confusion.png",dpi=180);plt.close(fig)
    control=json.loads((REPORT_DIR/"psi_control.json").read_text())["psi"]
    drift=json.loads((REPORT_DIR/"psi_drift.json").read_text())["psi"]
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(len(control))
    ax.bar(x-w/2,list(control.values()),w,label="Контроль"); ax.bar(x+w/2,list(drift.values()),w,label="Дрейф")
    ax.axhline(.2,c="red",ls="--",label="Порог 0.2");ax.set_xticks(x,list(control));ax.set_ylabel("PSI");ax.legend()
    fig.tight_layout();fig.savefig(REPORT_DIR/"psi.png",dpi=180);plt.close(fig)
