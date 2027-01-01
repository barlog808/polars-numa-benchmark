import polars as pl
import numpy as np
import argparse
import os
import signal
import gc
from time import sleep

parser = argparse.ArgumentParser(description="Polars NUMA Benchmark - Lvl 2")
parser.add_argument('--op', choices=['join', 'groupby'], required=True)
parser.add_argument('--size-mb', type=int, required=True)
parser.add_argument('--runs', type=int, default=10)
args = parser.parse_args()

# 🔥 FIX TAILLE EXACTE : 1 Mo = 1 048 576 octets.
# 2 colonnes de 32 bits (4 octets) = 8 octets par ligne.
# 1 048 576 / 8 = 131 072 lignes par Mégaoctet.
# 🔥 FIX TAILLE EXACTE ET REPRODUCTIBILITÉ
np.random.seed(42)
rows = args.size_mb * 131072

# 🔥 FIX MÉMOIRE & JOIN : Typage strict 32 bits et ID dynamiques (0 -> rows)
df_orders = pl.DataFrame({
    "client_id": np.random.randint(0, rows, rows, dtype=np.uint32),
    "amount": np.random.rand(rows).astype(np.float32)
})

# On remplace les strings ("North", etc.) par des int pour éviter l'overhead mémoire
df_clients = pl.DataFrame({
    "client_id": np.random.randint(0, rows, rows, dtype=np.uint32),
    "region": np.random.randint(1, 5, rows, dtype=np.uint32) 
})

# Verrouillage Polars
df_orders = df_orders.cast({"client_id": pl.UInt32, "amount": pl.Float32})
df_clients = df_clients.cast({"client_id": pl.UInt32, "region": pl.UInt32})

PARENT_PID = os.getppid()

for i in range(args.runs):
    
    os.kill(PARENT_PID, signal.SIGUSR1)
    sleep(0.5) 
    
    gc.disable()
    
    if args.op == 'join':
        result = df_orders.join(df_clients, on="client_id", how="inner")
    elif args.op == 'groupby':
        result = df_clients.group_by("region").agg(pl.col("client_id").count())
        
    res_shape = result.shape # Force le calcul matériel
    
    gc.enable()
    
    os.kill(PARENT_PID, signal.SIGUSR2)
    sleep(0.5) 
    
    gc.collect()
