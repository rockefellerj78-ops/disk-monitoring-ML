import pandas as pd

failed = pd.read_parquet("H:/smart/failed_disks.parquet")
healthy = pd.read_parquet("H:/smart/healthy_disks.parquet")

print("=== failed ===")
print(failed.shape)
print(failed.dtypes)
print(failed.head(2))

print("\n=== healthy ===")
print(healthy.shape)
print(healthy.dtypes)
print(healthy.head(2))

