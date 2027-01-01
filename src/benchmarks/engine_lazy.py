import sys
import time
import polars as pl
import numpy as np

N_ROWS = int(sys.argv[1])

df_a = pl.LazyFrame({
    "id_client": np.random.randint(0, 5_000_000, N_ROWS),
    "montant": np.random.rand(N_ROWS) * 100
})

df_b = pl.LazyFrame({
    "id_client": np.random.randint(0, 5_000_000, N_ROWS),
    "score_fidelite": np.random.rand(N_ROWS) * 10
})

t0 = time.time()
df_final = (
    df_a.join(df_b, on="id_client", how="inner")
    .group_by("id_client")
    .agg(
        pl.col("montant").sum(),
        pl.col("score_fidelite").mean()
    )
).collect(engine="streaming")
t_total = time.time() - t0

print(f"0.00,{t_total:.2f}")
