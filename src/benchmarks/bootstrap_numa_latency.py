import sys
import time
import polars as pl
import numpy as np
import gc

if len(sys.argv) < 2:
    sys.exit(1)

gb_target = float(sys.argv[1])
bytes_per_row = 32
bytes_in_gb = 1024**3
N_ROWS = int((gb_target * bytes_in_gb) / bytes_per_row)

# Limitation des doublons pour éviter le crash mémoire (OOM)
MAX_ID = N_ROWS

N_ITERS = 10
N_BOOTSTRAPS = 1000

df_a = pl.LazyFrame({
    "id_client": np.random.randint(0, MAX_ID, N_ROWS),
    "montant": np.random.rand(N_ROWS) * 100
})

df_b = pl.LazyFrame({
    "id_client": np.random.randint(0, MAX_ID, N_ROWS),
    "score_fidelite": np.random.rand(N_ROWS) * 10
})

t_joins = []
t_groups = []

for _ in range(N_ITERS):
    # 1. Join
    t0 = time.time()
    df_joined = df_a.join(df_b, on="id_client", how="inner").collect(engine="streaming").lazy()
    t_joins.append(time.time() - t0)
    
    # 2. GroupBy
    t1 = time.time()
    df_final = (
        df_joined.group_by("id_client")
        .agg(
            pl.col("montant").sum(),
            pl.col("score_fidelite").mean()
        )
    ).collect(engine="streaming")
    t_groups.append(time.time() - t1)
    
    # Nettoyage de la RAM entre chaque itération
    del df_joined
    del df_final
    gc.collect()

t_joins = np.array(t_joins)
t_groups = np.array(t_groups)

# Calcul du Bootstrap
boot_joins = np.random.choice(t_joins, size=(N_BOOTSTRAPS, N_ITERS), replace=True).mean(axis=1)
boot_groups = np.random.choice(t_groups, size=(N_BOOTSTRAPS, N_ITERS), replace=True).mean(axis=1)

ci_j_low, ci_j_high = np.percentile(boot_joins, [2.5, 97.5])
ci_g_low, ci_g_high = np.percentile(boot_groups, [2.5, 97.5])

# Sortie formatée pour injection directe dans le CSV
print(f"{np.mean(t_joins):.4f},{ci_j_low:.4f},{ci_j_high:.4f},{np.mean(t_groups):.4f},{ci_g_low:.4f},{ci_g_high:.4f}")
