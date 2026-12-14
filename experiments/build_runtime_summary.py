"""汇总各方法在 9 项基准上的平均单次运行时间（秒），输出 runtime_summary.csv / .md。
数据来源：gcastle_baselines/MASTER_SUMMARY_ALL9.csv、fm_vs_iclr2020/master_summary.csv、alias_pilot/summary.csv。
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = ["exp1_12_eq_gauss", "exp1_12_eq_lingam", "exp1_12_uneq_gauss", "exp1_12_uneq_lingam",
         "exp1_30_gauss", "exp1_30_lingam", "exp2_quad", "exp3_gp", "exp4_sachs"]
SHORT = ["12-eq-G", "12-eq-L", "12-uneq-G", "12-uneq-L", "30-G", "30-L", "Quad", "GP", "Sachs"]

rows = {}  # (paradigm, method) -> {bench: time}


def put(paradigm, method, bench, t):
    if pd.notna(t):
        rows.setdefault((paradigm, method), {})[bench] = float(t)


# 1) RL + 非 RL 基线（gCastle 汇总，已含 MARL-CD/CORL-2/RL-BIC2）
g = pd.read_csv(os.path.join(ROOT, "gcastle_baselines", "MASTER_SUMMARY_ALL9.csv"))
PARA = {"MARL-CD": "RL", "MARL-CD (OrdElite)": "RL", "MARL-CD (T30,U180)": "RL",
        "CORL-2": "RL", "RL-BIC2": "RL"}
NAME = {"MARL-CD (OrdElite)": "MARL-CD", "MARL-CD (T30,U180)": "MARL-CD (base, 30 节点)",
        "GOLEM-EV": "GOLEM", "GOLEM-NV": "GOLEM"}
for _, r in g.iterrows():
    m = r["Method"]
    put(PARA.get(m, "非 RL"), NAME.get(m, m), r["Benchmark"], r["Time_s"])

# 2) 基础模型（零样本推断时间；剪枝时间未单独计）
f = pd.read_csv(os.path.join(ROOT, "fm_vs_iclr2020", "master_summary.csv"))
for _, r in f[f["method"].isin(["CDFM", "TabCausal"])].iterrows():
    put("基础模型", r["method"], r["exp"], r["time_mean"])

# 3) ALIAS（BIC2 协议）
a = pd.read_csv(os.path.join(ROOT, "alias_pilot", "summary.csv"))
a = a[a["benchmark"].str.endswith("_BIC2")].copy()
a["bench"] = a["benchmark"].str.replace("_BIC2", "", regex=False)
for lab, key in [("ALIAS (matched)", "ALIAS (matched) [det]"), ("ALIAS (5000 步)", "ALIAS (5000st) [det]")]:
    for _, r in a[a["method"] == key].iterrows():
        put("RL", lab, r["bench"], r["time_sec"])

ORDER = ["MARL-CD", "MARL-CD (base, 30 节点)", "CORL-2", "RL-BIC2", "ALIAS (matched)", "ALIAS (5000 步)",
         "GOLEM", "NOTEARS", "NOTEARS-MLP", "GraN-DAG", "DAG-GNN", "GES", "PC", "DirectLiNGAM",
         "CDFM", "TabCausal"]
recs = []
for (p, m), d in rows.items():
    rec = {"范式": p, "方法": m}
    rec.update({s: d.get(b) for b, s in zip(BENCH, SHORT)})
    recs.append(rec)
df = pd.DataFrame(recs)
df["_o"] = df["方法"].map({m: i for i, m in enumerate(ORDER)})
df = df.sort_values("_o").drop(columns="_o").reset_index(drop=True)
df.to_csv(os.path.join(ROOT, "runtime_summary.csv"), index=False, float_format="%.2f", encoding="utf-8-sig")


def fmt(v):
    if pd.isna(v):
        return "—"
    return f"{v:.2f}" if v < 10 else f"{v:.0f}" if v >= 1000 else f"{v:.1f}"


lines = ["# 各方法平均单次运行时间（秒，50 种子均值；Sachs 为 50 次重复）", "",
         "| 范式 | 方法 | " + " | ".join(SHORT) + " |",
         "|---|---|" + "---:|" * len(SHORT)]
for _, r in df.iterrows():
    lines.append(f"| {r['范式']} | {r['方法']} | " + " | ".join(fmt(r[s]) for s in SHORT) + " |")
lines += ["", "注：MARL-CD 30 节点为 OrdElite (T60,U250, ~241k 评估)；base 为 T30,U180 (~87k 评估)。"
          "GOLEM 等方差基准用 EV、不等方差用 NV。CDFM/TabCausal 为 GPU 零样本推断时间（不含 GAM 剪枝）。"
          "CDFM/TabCausal 在 Sachs 上为确定性单次推断。"
          "ALIAS 仅跑 BIC2 协议下 6 项基准，30-G matched 为 240k 评估。硬件：RTX 3060 12GB。"]
open(os.path.join(ROOT, "runtime_summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
