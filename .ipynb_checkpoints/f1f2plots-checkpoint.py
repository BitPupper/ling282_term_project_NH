import numpy as np
import matplotlib.pyplot as plt

if "records" not in globals():
    print("`records` not found in this session -- reloading from the dataset "
          "(no training needed, just data loading).")
    from simclr_vowels import load_records, VOWELS

    sr = 16000
    records = load_records(sr)
else:
    print("Reusing `records` already in memory from this session.")
    from simclr_vowels import VOWELS

SUBPLOTS = ["men", "women", "boys", "girls"] 


def normalize_group_name(g):
    g = str(g).lower()
    mapping = {"m": "men", "w": "women", "b": "boys", "g": "girls",
              "man": "men", "woman": "women", "boy": "boys", "girl": "girls"}
    return mapping.get(g, g)


by_group = {}
for r in records:
    if r["formants"] is None:
        continue
    f1, f2 = r["formants"][0], r["formants"][1]
    if np.isnan(f1) or np.isnan(f2):
        continue
    g = normalize_group_name(r["group"])
    by_group.setdefault(g, []).append((f1, f2, r["vowel"]))

groups_present = [g for g in SUBPLOTS if g in by_group]
groups_present += [g for g in by_group if g not in groups_present]  # any unexpected labels
if not groups_present:
    raise ValueError("No records had both a valid group label and valid F1/F2. "
                      "Check records[0]['group'] and records[0]['formants'] by hand.")
print(f"Groups found: {groups_present} "
      f"(token counts: {[len(by_group[g]) for g in groups_present]})")

vowel_order = list(VOWELS.keys())
cmap = plt.get_cmap("tab20")
vowel_color = {v: cmap(i / max(1, len(vowel_order) - 1)) for i, v in enumerate(vowel_order)}


def plot_panel(ax, entries, title):
    for v in vowel_order:
        pts = [(f1, f2) for f1, f2, vv in entries if vv == v]
        if not pts:
            continue
        f1s, f2s = zip(*pts)
        ax.scatter(f2s, f1s, s=18, alpha=0.75, color=vowel_color[v],
                  label=f"{v} /{VOWELS[v][0]}/")
    ax.invert_xaxis()  # convention: F2 decreasing left-to-right
    ax.invert_yaxis()  # convention: F1 decreasing bottom-to-top (mimics vowel height)
    ax.set_xlabel("F2 (Hz)")
    ax.set_ylabel("F1 (Hz)")
    ax.set_title(title)


n = len(groups_present)
fig, axes = plt.subplots(1, n, figsize=(6 * n, 6), squeeze=False)
axes = axes[0]
for ax, g in zip(axes, groups_present):
    plot_panel(ax, by_group[g], f"F1 vs F2 -- {g} (n={len(by_group[g])})")
axes[-1].legend(markerscale=1.5, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()
fig.savefig("f1_f2_by_group.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved f1_f2_by_group.png")

for g in groups_present:
    fig, ax = plt.subplots(figsize=(7, 6))
    plot_panel(ax, by_group[g], f"F1 vs F2 -- {g} (n={len(by_group[g])})")
    ax.legend(markerscale=1.2, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fname = f"f1_f2_{g}.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", fname)