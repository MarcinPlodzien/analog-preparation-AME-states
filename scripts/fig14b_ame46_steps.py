#!/usr/bin/env python3
"""Fig. 14(b) of the paper (fig_ame46_steps.pdf, Appendix F 2): loss L_AME (left axis) and entanglement entropy S_vN of
the three balanced cuts AB|CD, AC|BD, AD|BC (right axis) after each of the 33 steps of the K = 16 six-level sequence.

Model: the preparation starts from the maximally entangled pairs |Omega_6>_AC |Omega_6>_BD, Eq. (F4), and applies to A
and B the drive layers R^(k) = R^(k)_A x R^(k)_B (level phases and two-level rotations, Eqs. (F9), (F10)) alternating
with the coupling evolutions Q_k, Eq. (F7), in the order of Eq. (F8). Drive layers act on each party separately and
leave every entropy unchanged; the coupling evolutions change it (shaded steps). The loss is Eq. (16) with the excess
purities of Eq. (14) of the three cuts. At the end all three cuts reach S_vN = log2 36 and the loss vanishes.
Input: data/derived/ame46_latin_square/qudit_K16_sequence.json (the key 'two_level_rotations' holds the two-level rotations, the key
'evolutions' the coupling evolutions) and the state psi_96 of scripts/ame46_latin_square/latin46_state.py.
Output: outputs/fig_ame46_steps.{pdf,png}
Run: python scripts/fig14b_ame46_steps.py [--out DIR]
"""
import argparse, json, os, sys
import numpy as np
from scipy.linalg import expm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "ame46_latin_square"))
from latin46_state import latin46

ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "outputs")); OUT = ap.parse_args().out
os.makedirs(OUT, exist_ok=True)
psi96 = latin46()
seq = json.load(open(os.path.join(ROOT, "data", "derived", "ame46_latin_square", "qudit_K16_sequence.json")))
x = np.arange(6) // 3; y = np.arange(6) % 3                       # level a = 3x + y
O = {"Z": (-1.0) ** x, "n": 1.0 * y, "n^2": 1.0 * y ** 2, "Zn": (-1.0) ** x * y, "Zn^2": (-1.0) ** x * y ** 2}

def rotation(a, theta, phi):                                       # Eq. (F9)
    h = np.zeros((6, 6), complex); h[a + 1, a] = np.exp(1j * phi); h[a, a + 1] = np.exp(-1j * phi); return expm(-1j * theta * h)
def drive_layer(spec):                                             # Eq. (F10): level phases first
    R = np.diag(np.exp(1j * np.array(spec["phase_shifts"])))
    for r in spec["two_level_rotations"]: R = rotation(r["levels"][0], r["area"], r["phase"]) @ R
    return R
def coupling(J):                                                   # Eq. (F7), g = 0
    return np.diag(np.exp(-1j * sum(v * np.kron(O[k.split(" ")[0][:-2]], O[k.split(" ")[1][:-2]]) for k, v in J.items())))
def cut_data(state):                                               # S_vN and excess purity e_S of AB|CD, AC|BD, AD|BC
    t = state.reshape(6, 6, 6, 6); out = []
    for perm in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
        w = np.linalg.svd(t.transpose(perm).reshape(36, 36), compute_uv=False) ** 2
        e = (np.sum(w ** 2) - 1 / 36) / (1 - 1 / 36); w = w[w > 1e-15]; out.append((-(w * np.log2(w)).sum(), e))
    return np.array(out)

pairs = (np.eye(36) / 6).astype(complex)                          # |Omega_6>_AC|Omega_6>_BD as (A,B) x (C,D) matrix
U = np.eye(36, dtype=complex); data = [cut_data(pairs)]; kinds = ["start"]
for k in range(seq["K"] + 1):
    layer = {s["party"]: s for s in seq["rotations"][k]}
    U = np.kron(drive_layer(layer["A"]), drive_layer(layer["B"])) @ U; data.append(cut_data(U @ pairs)); kinds.append("R")
    if k < seq["K"]:
        U = coupling(seq["evolutions"][k]) @ U; data.append(cut_data(U @ pairs)); kinds.append("Q")
data = np.array(data); S, loss = data[:, :, 0], data[:, :, 1].mean(axis=1)
final = (U @ pairs).reshape(-1); assert abs(abs(np.vdot(psi96.reshape(-1), final)) - 1) < 1e-12 and loss[-1] < 1e-12
assert np.allclose(S[-1], np.log2(36))

plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})
fig = plt.figure(figsize=(3.4, 1.75)); ax = fig.add_axes([0.15, 0.25, 0.68, 0.68])
steps = np.arange(len(loss))
for i, kd in enumerate(kinds):                                     # shade the coupling evolutions
    if kd == "Q": ax.axvspan(i - 0.5, i + 0.5, color="#BCCDE6", alpha=0.35, lw=0)
ax.plot(steps, loss, "-.", color="#D62728", lw=1.8, label=r"loss $\mathcal{L}_{\rm AME}$")
ax.set_xlim(-0.5, steps[-1] + 0.5); ax.set_ylim(0, 0.372); ax.set_yticks([0, 0.1, 0.2, 0.3]); ax.set_yticklabels(["0", "0.1", "0.2", "0.3"])
qpos = [i for i, kd in enumerate(kinds) if kd == "Q"]
ax.set_xticks([0] + qpos[3::4]); ax.set_xticklabels(["0"] + [str(i) for i in qpos[3::4]])
ax.tick_params(labelsize=7.5, length=2); ax.tick_params(axis="y", colors="#D62728")
ax.set_xlabel("step of the sequence", fontsize=9, labelpad=1); ax.set_ylabel(r"loss $\mathcal{L}_{\rm AME}$", fontsize=9, labelpad=2, color="#D62728")
ex = ax.twinx(); smax = np.log2(36)
for c, (lab, ls, col) in enumerate([(r"$AB|CD$", "-", "#4C72B0"), (r"$AC|BD$", "--", "#DD8452"), (r"$AD|BC$", ":", "#55A868")]):
    ex.plot(steps, S[:, c], ls, color=col, lw=1.7, label=lab)
ex.axhline(smax, color="0.3", lw=0.8, ls=(0, (3, 2))); ex.set_ylim(0, smax * 1.117); ex.set_yticks([0, 2, 4, smax]); ex.set_yticklabels(["0", "2", "4", r"$\log_2 36$"])
ex.tick_params(labelsize=7.5, length=2); ex.set_ylabel(r"entropy $S_{\rm vN}$", fontsize=9, labelpad=2)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ex.get_legend_handles_labels()
ex.legend(h2 + h1, l2 + l1, fontsize=6.3, loc="center right", bbox_to_anchor=(1.0, 0.45), frameon=False, handlelength=1.8, labelspacing=0.2)
for a in (ax, ex): a.spines["top"].set_visible(False)
fig.savefig(os.path.join(OUT, "fig_ame46_steps.pdf")); fig.savefig(os.path.join(OUT, "fig_ame46_steps.png"), dpi=220)
print("saved", os.path.join(OUT, "fig_ame46_steps.pdf"), "| final overlap 1, loss", f"{loss[-1]:.1e}", "| steps:", len(loss) - 1)
