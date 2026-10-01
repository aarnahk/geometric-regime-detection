"""Task 3: SPY/TLT/UUP/GLD panel, 14 crises. Does widening make more crises visible?

A crisis is visible if any asset's realized-vol control clears its floor.

    python scripts/multiasset_panel.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from causal_eval import N, SEED, raw_channels, zscored  # noqa: E402
from multi_crisis_panel import (  # noqa: E402
    COUNT_PCT,
    align_panel,
    count_statistic,
    panel_null_tests,
)
from null_model import bh_fdr  # noqa: E402
from qgmrd.baseline import realized_vol_series  # noqa: E402
from qgmrd.crises import CRISIS_WINDOWS, MIN_PRECUTOFF_ROWS  # noqa: E402
from qgmrd.crises import context as crisis_context  # noqa: E402
from qgmrd.data import load_multi_asset_prices  # noqa: E402
from qgmrd.features import build_features_multiasset  # noqa: E402
from qgmrd.operators import random_hermitian_operators  # noqa: E402

ASSETS = ("SPY", "TLT", "UUP", "GLD")
CONTROLS = [f"rv_{a}" for a in ASSETS]
FDR_ALPHA = 0.05


def main() -> None:
    prices = load_multi_asset_prices()
    features = build_features_multiasset(prices, aggregate="AR")
    idx = features.index
    p = min(8, features.shape[1])
    ops = random_hermitian_operators(p, n=N, seed=SEED)
    returns = np.log(prices["SPY"]).diff().reindex(idx).values  # HMM baseline on SPY
    rv = {a: realized_vol_series(prices[a]).reindex(idx).values for a in ASSETS}

    print("\n" + "=" * 100)
    print("MULTI-ASSET PANEL (Task 3) -- SPY/TLT/UUP/GLD, AR aggregate")
    print("=" * 100)

    panel: list[dict] = []
    skipped: list[tuple[str, int]] = []
    for name, sm, em in CRISIS_WINDOWS:
        ctx = crisis_context(idx, sm, em)
        if ctx["n_window"] == 0 or ctx["n_pre"] < MIN_PRECUTOFF_ROWS:
            skipped.append((name, ctx.get("n_pre", 0)))
            continue
        pre = ctx["pre"]
        sc = StandardScaler().fit(features.values[pre])
        pc = PCA(n_components=p, random_state=SEED).fit(sc.transform(features.values[pre]))
        Xp = normalize(pc.transform(sc.transform(features.values)))
        raw = raw_channels(Xp, ops, returns, hmm_fit=pre)
        for a in ASSETS:
            raw[f"rv_{a}"] = rv[a]  # controls need no fitting; same series each crisis
        panel.append({"name": name, "ctx": ctx, "z": zscored(raw)})
        print(f"  fitted {name:<22} {ctx['start'].date()} -> {ctx['end'].date()} "
              f"({ctx['n_window']:>3}d), {ctx['n_pre']} pre-cutoff rows")

    print("\nSKIPPED (< %d pre-cutoff rows), pre-registered:" % MIN_PRECUTOFF_ROWS)
    for name, n_pre in skipped:
        print(f"  {name:<22} {n_pre} pre-cutoff rows")
    K = len(panel)
    print(f"\nPanel size: {K} crises (expected 14).")

    tested = [c for c in panel[0]["z"] if c not in CONTROLS]
    channels = tested + CONTROLS
    Zs, Ms = align_panel(panel, channels)
    results = {ch: panel_null_tests(Zs[ch], Ms[ch]) for ch in channels}
    counts = {ch: {fam: count_statistic(results[ch]["real_per_crisis"],
                                        results[ch][f"draws_{fam}"], COUNT_PCT)
                   for fam in ("a", "b")} for ch in channels}

    # ---- VISIBILITY HEADLINE -------------------------------------------------
    print("\n" + "=" * 100)
    print("VISIBILITY -- per-asset realized-vol control, null (a), which crises each clears")
    print("=" * 100)
    per_asset_which = {}
    for a in ASSETS:
        which = counts[f"rv_{a}"]["a"]["which"]
        per_asset_which[a] = set(which.tolist())
        names = ", ".join(panel[i]["name"] for i in which) if len(which) else "(none)"
        print(f"  {a:<4} clears {len(which)}/{K}: {names}")

    spy_which = per_asset_which["SPY"]
    union = set().union(*per_asset_which.values())
    added = union - spy_which
    print("-" * 100)
    print(f"  SPY-alone baseline : {len(spy_which)} of {K}  "
          f"({', '.join(panel[i]['name'] for i in sorted(spy_which)) or 'none'})")
    print(f"  UNION (any asset)  : {len(union)} of {K}  "
          f"({', '.join(panel[i]['name'] for i in sorted(union)) or 'none'})")
    print(f"  crises ADDED by TLT/UUP/GLD beyond SPY: {len(added)}  "
          f"({', '.join(panel[i]['name'] for i in sorted(added)) or 'none'})")
    print("\nH(multi-asset): visible count rises materially above the SPY-alone")
    print(f"baseline of 2. Observed union = {len(union)}; SPY-alone = {len(spy_which)}.")

    # per-crisis |d| vs own floor -- DESCRIPTIVE; explains the negative count.
    print("\n" + "-" * 100)
    print("PER-CRISIS realized-vol |d| / own 95th-pct floor (* = clears).")
    print("-" * 100)
    print(f"{'crisis':<22}" + "".join(f"{a:>13}" for a in ASSETS))
    for i, pc_ in enumerate(panel):
        row = f"{pc_['name']:<22}"
        for a in ASSETS:
            d = results[f"rv_{a}"]["real_per_crisis"][i]
            th = counts[f"rv_{a}"]["a"]["thresh"][i]
            row += f"{d:>7.2f}/{th:<4.2f}{'*' if d > th else ' '}"
        print(row)

    # ---- geometric channels: EXPLORATORY count + FDR ------------------------
    print("\n" + "=" * 100)
    print("GEOMETRIC CHANNELS -- EXPLORATORY. Same ceiling as the SPY/DIA panel:")
    print("=" * 100)
    print(f"{'channel':<20}{'count(a)':>9}{'p(a)':>9}{'count(b)':>10}{'p(b)':>9}{'tau':>7}")
    print("-" * 64)
    for ch in sorted(tested, key=lambda c: -counts[c]["a"]["count"]):
        cA, cB, r = counts[ch]["a"], counts[ch]["b"], results[ch]
        print(f"{ch:<20}{cA['count']:>9d}{cA['p']:>9.4f}{cB['count']:>10d}"
              f"{cB['p']:>9.4f}{r['tau_max']:>7.0f}")
    print("-" * 64)
    for a in ASSETS:
        ch = f"rv_{a}"
        cA, cB, r = counts[ch]["a"], counts[ch]["b"], results[ch]
        print(f"{ch + ' (CTRL)':<20}{cA['count']:>9d}{cA['p']:>9.4f}"
              f"{cB['count']:>10d}{cB['p']:>9.4f}{r['tau_max']:>7.0f}")

    keys, pvals = [], []
    for ch in tested:
        keys += [f"{ch}/(a)", f"{ch}/(b)"]
        pvals += [counts[ch]["a"]["p"], counts[ch]["b"]["p"]]
    q = bh_fdr(pvals)
    n_pass = int((np.array(q) < FDR_ALPHA).sum())
    print(f"\n{n_pass}/{len(pvals)} geometric tests survive BH-FDR at q<{FDR_ALPHA} "
          f"(vs {len(pvals) * FDR_ALPHA:.1f} expected by chance). Controls excluded "
          f"from the family.")
    print("=" * 100 + "\n")


if __name__ == "__main__":
    main()
