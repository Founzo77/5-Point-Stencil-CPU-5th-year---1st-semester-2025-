import argparse
from io import StringIO
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------- Helpers ---------

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def parse_name(name: str):
    """
    Parse des champs depuis la colonne 'name' du type :
      "Stencil/scalar_double/nx:256/ny:256/niters:100/real_time_mean"
    -> dict(prefix, kernel, nx, ny, niters, metric)
    Parser *tolérant* (pas de regex compliquée).
    """
    try:
        s = str(name).strip().strip('"')
        parts = s.split('/')
        d = {"prefix": None, "kernel": None, "nx": None, "ny": None, "niters": None, "metric": None}
        if len(parts) >= 2:
            d["prefix"] = parts[0]
            d["kernel"] = parts[1]
        # champs "k:v"
        for p in parts:
            if ':' in p:
                k, v = p.split(':', 1)
                if k == 'nx':
                    d['nx'] = int(v)
                elif k == 'ny':
                    d['ny'] = int(v)
                elif k == 'niters':
                    d['niters'] = int(v)
        # le dernier segment sans ":" est souvent la métrique (ex: real_time_mean)
        if parts and ':' not in parts[-1]:
            d['metric'] = parts[-1]
        return d
    except Exception:
        return {"prefix": None, "kernel": None, "nx": None, "ny": None, "niters": None, "metric": None}

def to_seconds(value, unit):
    """Convertit une valeur de temps en secondes. Tolère unit None/NaN/float/str."""
    if pd.isna(value):
        return np.nan
    # normalise l'unité en chaîne sûre
    if not isinstance(unit, str):
        unit = ''
    unit = unit.lower()
    try:
        v = float(value)
    except Exception:
        return np.nan
    if unit in ('ns', 'nanosecond', 'nanoseconds'):
        return v / 1e9
    if unit in ('us', 'µs', 'microsecond', 'microseconds'):
        return v / 1e6
    if unit in ('ms', 'millisecond', 'milliseconds'):
        return v / 1e3
    # sinon on suppose secondes (ou CV sans unité)
    return v

def read_any_bench_file(path: Path):
    """
    - Si le fichier contient directement une table CSV (ligne 1 commence par 'name,iterations,...')
      on lit le CSV.
    - Sinon on cherche la ligne 'name,iterations,...' dans un texte puis on lit ce CSV.
    Renvoie (meta: dict, df: DataFrame)
    """
    text = path.read_text(encoding='utf-8', errors='ignore')
    lines = text.splitlines()
    meta = {}

    # détecte la ligne d'entête CSV
    csv_start = None
    for i, line in enumerate(lines):
        if line.lstrip('\ufeff').strip().startswith('name,iterations,real_time'):
            csv_start = i
            break

    if csv_start is None:
        raise RuntimeError("Impossible de trouver l'entête CSV ('name,iterations,real_time, ...').")

    # métadonnées : tout ce qui est avant la table
    if csv_start > 0:
        # Première ligne : timestamp si possible
        first = lines[0].strip()
        if first:
            meta['timestamp_raw'] = first
            try:
                meta['timestamp_iso'] = datetime.fromisoformat(first.replace('Z', '+00:00')).isoformat()
            except Exception:
                pass
        for line in lines[1:csv_start]:
            if ':' in line:
                k, v = line.split(':', 1)
                meta[k.strip()] = v.strip()

    csv_text = '\n'.join(lines[csv_start:])
    df = pd.read_csv(StringIO(csv_text))

    # enrichit avec les infos parsées depuis "name"
    parsed = df['name'].apply(parse_name).apply(pd.Series)
    for col in ['prefix', 'kernel', 'nx', 'ny', 'niters', 'metric']:
        if col not in df.columns:
            df[col] = parsed[col]
        else:
            df[col] = df[col].fillna(parsed[col])

    # corrige nx/ny/niters nuls
    for col in ['nx', 'ny', 'niters']:
        def _fix(val, idx):
            try:
                if pd.isna(val) or int(val) == 0:
                    return int(parsed[col][idx])
                return int(val)
            except Exception:
                return parsed[col][idx]
        df[col] = [ _fix(df.loc[i, col], i) for i in df.index ]

    # normalisation temps (time_unit peut être NaN/float)
    df['real_time_s'] = df.apply(lambda r: to_seconds(r.get('real_time'), r.get('time_unit')), axis=1)
    df['cpu_time_s']  = df.apply(lambda r: to_seconds(r.get('cpu_time'),  r.get('time_unit')), axis=1)

    # dérivés
    df['size_label'] = df['nx'].astype('Int64').astype(str) + 'x' + df['ny'].astype('Int64').astype(str)
    df['area'] = df['nx'].astype('Int64') * df['ny'].astype('Int64')
    denom = (df['nx'] * df['ny'] * df['niters']).replace(0, np.nan)
    df['time_per_element_s'] = df['real_time_s'] / denom

    return meta, df


def save_fig(fig, outdir: Path, basename: str):
    ensure_dir(outdir)
    p_png = outdir / f"{basename}.png"
    fig.tight_layout()
    fig.savefig(p_png, dpi=150, bbox_inches='tight')
    plt.close(fig)


# --------- Plotters ---------

def plot_scaling_per_niters(df, out_viz: Path):
    g = df[df['name'].str.contains('/real_time_mean', na=False)]
    for niter, sub in sorted(g.groupby('niters'), key=lambda t: t[0]):
        sub2 = sub.sort_values('area')
        fig, ax = plt.subplots(figsize=(9, 5.2))
        ax.plot(sub2['size_label'], sub2['real_time_s'], marker='o')
        ax.set_title(f"Scaling — niters={niter}")
        ax.set_xlabel("Problem size (nx×ny)")
        ax.set_ylabel("real_time_mean (s)")
        ax.grid(True, axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        save_fig(fig, out_viz, f"scaling_niters_{niter}")

def plot_scaling_square_per_niters(df, out_viz: Path):
    """
    Courbes de scaling pour les problèmes carrés uniquement (nx == ny),
    à partir des lignes real_time_mean.
    Sortie: viz/scaling_square_niters_<niters>.png
    """
    # On ne garde que les moyennes, et uniquement nx == ny
    g = df[df['name'].str.contains('/real_time_mean', na=False)].copy()
    g = g[g['nx'].astype('Int64') == g['ny'].astype('Int64')]

    if g.empty:
        # Rien à tracer => pas de tailles carrées dans les données
        return

    # Si plusieurs lignes par même taille (p.ex. plusieurs kernels/configs),
    # on agrège en prenant le temps minimal pour représenter le “meilleur cas”
    g_agg = (
        g.groupby(['niters', 'nx', 'ny'], as_index=False)
         .agg(real_time_s=('real_time_s', 'min'))
    )
    g_agg['size_label'] = g_agg['nx'].astype(int).astype(str) + 'x' + g_agg['ny'].astype(int).astype(str)

    for niter, sub in sorted(g_agg.groupby('niters'), key=lambda t: t[0]):
        sub = sub.sort_values('nx')
        fig, ax = plt.subplots(figsize=(9, 5.2))
        ax.plot(sub['size_label'], sub['real_time_s'], marker='o')
        ax.set_title(f"Scaling (nx=ny seulement) — niters={niter}")
        ax.set_xlabel("Problem size (nx=ny)")
        ax.set_ylabel("real_time_mean (s)")
        ax.grid(True, axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        save_fig(fig, out_viz, f"scaling_square_niters_{niter}")

def plot_heatmap_per_niters(df, out_viz: Path):
    g = df[df['name'].str.contains('/real_time_mean', na=False)]
    for niter, sub in sorted(g.groupby('niters'), key=lambda t: t[0]):
        piv = sub.pivot_table(values='real_time_s', index='ny', columns='nx', aggfunc='min')
        fig, ax = plt.subplots(figsize=(9, 7.5))
        im = ax.imshow(piv.values, aspect='auto', origin='lower')
        ax.set_title(f"real_time_mean (s) — niters={niter}")
        ax.set_xlabel("nx")
        ax.set_ylabel("ny")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([str(c) for c in piv.columns], rotation=45, ha='right')
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([str(i) for i in piv.index])
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label('real_time_mean (s)')
        save_fig(fig, out_viz, f"heatmap_niters_{niter}")

def plot_bandwidth(df, out_viz: Path):
    if 'GB/s' not in df.columns:
        return
    g = df[df['name'].str.contains('/real_time_mean', na=False)]
    for niter, sub in sorted(g.groupby('niters'), key=lambda t: t[0]):
        sub = sub.sort_values('area')
        fig, ax = plt.subplots(figsize=(9, 5.2))
        ax.plot(sub['size_label'], sub['GB/s'], marker='s')
        ax.set_title(f"Memory throughput — niters={niter}")
        ax.set_xlabel("Problem size (nx×ny)")
        ax.set_ylabel("GB/s (fourni)")
        ax.grid(True, axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        save_fig(fig, out_viz, f"throughput_niters_{niter}")

def plot_elements_per_sec(df, out_viz: Path):
    if 'elements/s' not in df.columns:
        return
    g = df[df['name'].str.contains('/real_time_mean', na=False)]
    for niter, sub in sorted(g.groupby('niters'), key=lambda t: t[0]):
        sub = sub.sort_values('area')
        fig, ax = plt.subplots(figsize=(9, 5.2))
        ax.plot(sub['size_label'], sub['elements/s'], marker='^')
        ax.set_title(f"Elements per second — niters={niter}")
        ax.set_xlabel("Problem size (nx×ny)")
        ax.set_ylabel("elements/s")
        ax.grid(True, axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        save_fig(fig, out_viz, f"elements_per_sec_niters_{niter}")

def plot_variability(df, out_viz: Path):
    cv = df[df['name'].str.endswith('/real_time_cv', na=False)].copy()
    if cv.empty:
        return
    cv['area'] = cv['nx'].astype('Int64') * cv['ny'].astype('Int64')
    for niter, sub in sorted(cv.groupby('niters'), key=lambda t: t[0]):
        sub2 = sub.sort_values('area')
        fig, ax = plt.subplots(figsize=(9, 5.2))
        # Dans ces lignes, la colonne 'real_time' stocke le CV
        ax.plot(sub2['size_label'], sub2['real_time'], marker='o')
        ax.set_title(f"Timing variability (CV) — niters={niter}")
        ax.set_xlabel("Problem size (nx×ny)")
        ax.set_ylabel("Coefficient of variation")
        ax.grid(True, axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        save_fig(fig, out_viz, f"cv_realtime_niters_{niter}")

def plot_time_per_element(df, out_viz: Path):
    g = df[df['name'].str.contains('/real_time_mean', na=False)]
    for niter, sub in sorted(g.groupby('niters'), key=lambda t: t[0]):
        sub = sub.sort_values('area')
        fig, ax = plt.subplots(figsize=(9, 5.2))
        ax.plot(sub['size_label'], sub['time_per_element_s'] * 1e9, marker='o')  # ns / élément / itération
        ax.set_title(f"Time per element per iter — niters={niter}")
        ax.set_xlabel("Problem size (nx×ny)")
        ax.set_ylabel("ns / element / iter")
        ax.grid(True, axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        save_fig(fig, out_viz, f"time_per_elem_niters_{niter}")


# --------- Summary Excel ---------

def write_summary_excel(meta, df, out_path: Path):
    ensure_dir(out_path.parent)
    with pd.ExcelWriter(out_path, engine='xlsxwriter') as xw:
        # Métadonnées
        if meta:
            pd.DataFrame([meta]).T.rename(columns={0: 'value'}).to_excel(xw, sheet_name='metadata')

        # Table nettoyée
        cols = [
            'prefix','kernel','niters','nx','ny','size_label','area',
            'real_time_s','cpu_time_s','time_unit',
            'GB/s','GB/s_dram','GFLOP/s','elements/s',
            'iterations','label','error_occurred','error_message','name'
        ]
        cols = [c for c in cols if c in df.columns]
        df[cols].to_excel(xw, sheet_name='runs', index=False)

        # Pivot des temps (mean)
        g = df[df['name'].str.contains('/real_time_mean', na=False)]
        if not g.empty:
            piv = g.pivot_table(values='real_time_s', index='size_label', columns='niters', aggfunc='min')
            piv.to_excel(xw, sheet_name='real_time_s_pivot')

        # Top throughput si dispo
        if 'GB/s' in df.columns and not g.empty:
            best = g.sort_values('GB/s', ascending=False).head(10)
            best.to_excel(xw, sheet_name='top_throughput', index=False)

        # Variabilité CV (ajout de 'area' corrigé)
        cv = df[df['name'].str.endswith('/real_time_cv', na=False)].copy()
        if not cv.empty:
            cv['area'] = cv['nx'].astype('Int64') * cv['ny'].astype('Int64')
            cv = cv[['niters','nx','ny','area','size_label','real_time']].rename(columns={'real_time':'cv'})
            cv.sort_values(['niters','area']).to_excel(xw, sheet_name='variability_cv', index=False)

        # Highlights
        highlights = []
        if not g.empty:
            fastest = g.sort_values('real_time_s').head(1).iloc[0]
            highlights.append({
                'note': 'Fastest total time (real_time_mean)',
                'niters': fastest['niters'],
                'size_label': fastest['size_label'],
                'value_s': fastest['real_time_s']
            })
            best_elem = g.sort_values('time_per_element_s').head(1).iloc[0]
            highlights.append({
                'note': 'Best time per element per iter',
                'niters': best_elem['niters'],
                'size_label': best_elem['size_label'],
                'value_ns_per_elem_per_iter': best_elem['time_per_element_s'] * 1e9
            })
            if 'GB/s' in g.columns:
                best_bw = g.sort_values('GB/s', ascending=False).head(1).iloc[0]
                highlights.append({
                    'note': 'Max GB/s (as given)',
                    'niters': best_bw['niters'],
                    'size_label': best_bw['size_label'],
                    'value_GB_s': best_bw['GB/s']
                })
        if highlights:
            pd.DataFrame(highlights).to_excel(xw, sheet_name='highlights', index=False)


# --------- Main ---------

def main():
    ap = argparse.ArgumentParser(description="Analyse un résultat de benchmark stencil et génère plots + summary.xlsx")
    ap.add_argument("input", type=Path, help="Chemin vers le CSV ou le fichier texte")
    ap.add_argument("--outdir-name", default="viz", help="Nom du sous-dossier de figures (defaut: viz)")
    args = ap.parse_args()

    src = args.input.resolve()
    if not src.exists():
        raise SystemExit(f"Fichier introuvable: {src}")

    base_dir = src.parent
    viz_dir = base_dir / args.outdir_name
    ensure_dir(viz_dir)

    meta, df = read_any_bench_file(src)

    # Export CSV nettoyé
    clean_csv = base_dir / f"viz/{src.stem}_clean.csv"
    df.to_csv(clean_csv, index=False)

    # Graphs demandés + supplémentaires
    plot_scaling_per_niters(df, viz_dir)
    plot_scaling_square_per_niters(df, viz_dir)
    plot_heatmap_per_niters(df, viz_dir)
    plot_bandwidth(df, viz_dir)
    plot_elements_per_sec(df, viz_dir)
    plot_variability(df, viz_dir)
    plot_time_per_element(df, viz_dir)

    # Summary
    write_summary_excel(meta, df, base_dir / "viz/summary.xlsx")

    print(f"[OK] Fichier lu : {src}")
    print(f"[OK] CSV nettoyé : {clean_csv}")
    print(f"[OK] Dossier figures : {viz_dir}")
    print(f"[OK] Summary : {base_dir/'viz/summary.xlsx'}")

if __name__ == "__main__":
    main()
