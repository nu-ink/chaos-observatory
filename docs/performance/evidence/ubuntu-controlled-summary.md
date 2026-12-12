# Independent Ubuntu controlled summary

Provenance: operator-supplied measured summary for `4b6948d5ad7c7165471ac2d257871855039a9406`.
Rendered locally; the raw `ubuntu-controlled.json` campaign is unavailable and its
import/schema verification remains pending. This file does not replace raw evidence.
Environment: Ubuntu VMware, Python 3.12.16, 2 vCPUs, approximately 15 GiB RAM.
Seed 20261211; five measured trials plus one warm-up per configuration.

| Workers | n | Min s | Median s | Mean s | Max s | Sample SD s | Reduction | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 2.547 | 2.549 | 2.564 | 2.587 | 0.021 | 0% | 1.000× |
| 2 | 5 | 1.711 | 1.759 | 1.759 | 1.802 | 0.033 | 31.018% | 1.450× |
| 4 | 5 | 1.372 | 1.384 | 1.387 | 1.407 | 0.013 | 45.697% | 1.842× |
| 8 | 5 | 1.219 | 1.231 | 1.233 | 1.248 | 0.012 | 51.698% | 2.070× |

Controlled equivalence is reported true, with zero mismatches, invalid structured
records, unexpected summaries, same-host overlaps, cooldown violations, worker-capacity
violations and outstanding-limit violations. Success is 75% in every configuration:
the fixed workload intentionally includes invalid feeds, HTTP failure and timeout
cases. This is not a production collection degradation. No controlled CPU/RSS or
per-run hashes were supplied in this summary; those fields remain unavailable here.

The combined controlled/live campaign contains 32 measured runs and four warm-ups.
Source registry SHA-256: `be3672510d4defbd5b0fb314adef1d04a0dca726ce2308736ba4e2d3fc7f96fc`.
Values retain supplied precision; percentage/speedup figures are not recalculated
from rounded display medians. See [typed evidence](ubuntu-acceptance-summary.json).
