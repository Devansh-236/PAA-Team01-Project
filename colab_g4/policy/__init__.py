# Eval 3: energy-aware lever-selection policy.
#   measured.py  every measured Eval 1 / Eval 2 cell as one table: (request type, batch, lever combination) -> ratios vs plain decoding
#   model.py     the energy and latency predictor (bytes model x step cost / tokens per step x clock), fitted from that table
#   select.py    the rules, the constrained choice, and the online acceptance correction
#   sim.py       stock vs best fixed vs policy vs oracle on traffic mixes (the policy chooses from the model; the outcome is scored
#                on measured cells wherever they exist)
# Design: docs/eval3/design.md.
