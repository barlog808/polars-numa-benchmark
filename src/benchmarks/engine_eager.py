import sys
import time
import polars as pl
import numpy as np

N_ROWS = int(sys.argv[1])

df_a = pl.DataFrame({
    "id_client": np.random.randint(0, 5_000_000, N_ROWS),
    "montant": np.random.rand(N_ROWS) * 100
})

df_b = pl.DataFrame({
    "id_client": np.random.randint(0, 5_000_000, N_ROWS),
    "score_fidelite": np.random.rand(N_ROWS) * 10
})

t0 = time.time()
df_joined = df_a.join(df_b, on="id_client", how="inner")
t_join = time.time() - t0

t1 = time.time()
df_grouped = df_joined.group_by("id_client").agg(
    pl.col("montant").sum(),
    pl.col("score_fidelite").mean()
)
t_groupby = time.time() - t1

print(f"{t_join:.2f},{t_groupby:.2f}")
