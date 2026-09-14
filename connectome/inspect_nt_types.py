import csv
import gzip
from collections import Counter

FILE = "data/flywire_test/connections_princeton.download"

counts = Counter()

with gzip.open(FILE, "rt", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        counts[row["nt_type"]] += 1

print("=" * 70)
print("FLYWIRE NEUROTRANSMITTER TYPES")
print("=" * 70)

for nt, count in counts.most_common():
    print(f"{nt:12s} {count:>12,}")

print()
print("Unique neurotransmitter labels:", len(counts))
