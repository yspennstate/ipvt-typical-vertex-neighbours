"""Print the LaTeX table tab:sim of the paper from sim_d2_pooled_out.txt and sim_d3_pooled_out.txt.
usage: python make_table.py"""
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/"


def parse(fn):
    txt = open(fn).read()
    out = {"head": txt.splitlines()[0]}
    m = re.search(r"vertex intensity ([\d.]+) \+- ([\d.]+); Theorem: .* = ([\d.]+)", txt)
    out["int"] = m.groups()
    rows = []
    for lab, pat in [("E R", r"E R +([\d.]+) \+- ([\d.]+) +Gamma\(d\+1\): +([\d.]+) +z=([-+\d.]+)"),
                     ("P(R<=3)", r"P\(R<=3\) ([\d.]+) \+- ([\d.]+) +Gamma\(d\+1\): ([\d.]+) +z=([-+\d.]+)"),
                     ("P(R<=4)", r"P\(R<=4\) ([\d.]+) \+- ([\d.]+) +Gamma\(d\+1\): ([\d.]+) +z=([-+\d.]+)"),
                     ("E c", r"E support c \(pooled over facets\) ([\d.]+) \+- ([\d.]+) +law of Theorem: ([\d.]+) +z=([-+\d.]+)"),
                     ("E minL", r"E min\(L,([\d.]+)\) \(uniform edge\) ([\d.]+) \+- ([\d.]+) +formula ([\d.]+) +z=([-+\d.]+)")]:
        m = re.search(pat, txt)
        if m:
            rows.append((lab, m.groups()))
    out["rows"] = rows
    out["surv"] = re.findall(r"t=\(([^)]*)\): ([\d.]+) \+- ([\d.]+) \| ([\d.]+) \(z=([-+\d.]+)\) \| ([\d.]+) \| ([\d.]+)", txt)
    return out


def fmt_t(t):
    return "(" + ",".join(x.strip().rstrip("0").rstrip(".") if "." in x else x.strip() for x in t.split(",")) + ")"


lines = [r"\begin{table}[ht]", r"\centering\small",
         r"\caption{Simulation of $\cV_d$ against the theorems (two pooled runs per dimension). Columns: empirical value "
         r"$\pm$ one standard error; value from the theorems; product of the one-edge survival functions; sum of the "
         r"caps without union. In the rows $\Pp^0(L>t)$ the last three columns are averages over the frames $U$ of "
         r"the recorded vertices of $H(U,t)^{-(d+1)}$, of $\prod_iH(U,t_ie_i)^{-(d+1)}$ and of "
         r"$(1+\sum_i(H(U,t_ie_i)-1))^{-(d+1)}$, where $t_ie_i$ keeps only the threshold $t_i$.}\label{tab:sim}",
         r"\begin{tabular}{llllll}", r"\toprule",
         r"$d$ & quantity & simulation & theorem & product & sum of caps\\", r"\midrule"]
for d in (2, 3):
    o = parse(ROOT + f"sim_d{d}_pooled_out.txt")
    v, se, th = o["int"]
    lines.append(rf"{d} & $I_{{{d},0}}$ & ${v}\pm{se}$ & ${th}$ & & \\")
    for lab, g in o["rows"]:
        if lab == "E R":
            lines.append(rf" & $\E^0R$ & ${g[0]}\pm{g[1]}$ & ${g[2]}$ & & \\")
        elif lab.startswith("P(R"):
            x = lab[5]
            lines.append(rf" & $\Pp^0(R\le{x})$ & ${g[0]}\pm{g[1]}$ & ${g[2]}$ & & \\")
        elif lab == "E c":
            lines.append(rf" & $\E^0c_0$ & ${g[0]}\pm{g[1]}$ & ${g[2]}$ & & \\")
        elif lab == "E minL":
            tc = g[0].rstrip("0").rstrip(".")
            lines.append(rf" & $\E^0\min(L_I,{tc})$ & ${g[1]}\pm{g[2]}$ & ${g[3]}$ & & \\")
    for t, e, se, f, z, p, s in o["surv"]:
        lines.append(rf" & $\Pp^0(L>t)$, $t={fmt_t(t)}$ & ${e}\pm{se}$ & ${f}$ & ${p}$ & ${s}$\\")
    if d == 2:
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

print("\n".join(lines))
