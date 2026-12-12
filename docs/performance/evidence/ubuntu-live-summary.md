# Independent Ubuntu repeated live summary

Provenance: operator-supplied measured summary for `4b6948d5ad7c7165471ac2d257871855039a9406`.
Rendered locally; the raw `ubuntu-live.json` campaign is unavailable and its import
and failure-identity review remain pending. These statistics do not identify the
failed source in each of the twelve runs. Initial CO-SRC-001 evidence remains separate.
Environment: Ubuntu VMware, Python 3.12.16, 2 vCPUs, approximately 15 GiB RAM.
Seed 20261211; three measured trials per configuration, no live warm-ups.

| Workers | n | Min s | Median s | Mean s | Max s | Sample SD s | Reduction | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 52.095 | 53.685 | 54.147 | 56.660 | 2.318 | 0% | 1.000× |
| 2 | 3 | 28.393 | 28.643 | 29.355 | 31.030 | 1.456 | 46.647% | 1.874× |
| 4 | 3 | 24.844 | 27.671 | 27.694 | 30.568 | 2.863 | 48.457% | 1.940× |
| 8 | 3 | 24.357 | 24.915 | 24.987 | 25.689 | 0.669 | 53.591% | 2.155× |

| Workers | Peak RSS KiB range | Median CPU s | Feed success | Documents/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 443140–443352 | 15.740 | 97.5% | 20.490 |
| 2 | 458476–462228 | 16.380 | 97.5% | 38.404 |
| 4 | 470108–497912 | 16.240 | 97.5% | 39.753 |
| 8 | 480644–487964 | 16.320 | 97.5% | 44.151 |

Invalid structured records, collection-summary discrepancies, worker-capacity and
outstanding-limit violations are all reported zero. The campaign did not stop early.
Live controlled-equivalence is not applicable. Same-host overlap and cooldown were
**not measured by the live analyzer** and are represented as null, not zero.
Three samples per configuration do not establish reliable tail latency or a universal
optimum. Eight workers is the preferred measured operational choice; default stays 1.

Source registry SHA-256: `be3672510d4defbd5b0fb314adef1d04a0dca726ce2308736ba4e2d3fc7f96fc`.
See [typed evidence](ubuntu-acceptance-summary.json) and the [report](../CO-PERF-001.md).
