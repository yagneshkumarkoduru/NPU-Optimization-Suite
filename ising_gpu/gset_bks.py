"""Best-known Max-Cut values for the 71 G-set instances (as compiled on 2026-12-01).

Base column: "fpre" of Ma & Hao, Ann. Oper. Res. 248 (2017), Table 6, maxed with the
MOH column of the same table. Later improvements (each verified in the source text):
  G58 19294, G59 6088, G62 4872, G64 8752 (then 8753), G61 5799, G70 9595:
      Goudet, Goeffon, Hao, Comput. Oper. Res. 168 (2024) 106684, Table (BKS with star).
  G64 8753: Zick, Shukla, Marakov, "Cosm", arXiv:2605.30355 (2026).
  G72 7008, G77 9940, G81 14060 (Gurobi-certified optimal): Zick et al., arXiv:2505.18508
      and arXiv:2605.30355.
  G63 27047: population annealing, arXiv:2510.21105 (2025). A self-published 27050
      (github.com/kosza123/g63-maxcut-27050, not peer reviewed) is recorded separately.
G1..G54 values agree between Ma & Hao 2017 and Goudet et al. 2024 except G35, where
Ma & Hao list 7687 (TSHEA) and Goudet et al. 7686; the maximum (7687) is used.
"""

BKS = {
    1: 11624, 2: 11620, 3: 11622, 4: 11646, 5: 11631, 6: 2178, 7: 2006, 8: 2005, 9: 2054, 10: 2000,
    11: 564, 12: 556, 13: 582, 14: 3064, 15: 3050, 16: 3052, 17: 3047, 18: 992, 19: 906, 20: 941,
    21: 931, 22: 13359, 23: 13344, 24: 13337, 25: 13340, 26: 13328, 27: 3341, 28: 3298, 29: 3405,
    30: 3413, 31: 3310, 32: 1410, 33: 1382, 34: 1384, 35: 7687, 36: 7680, 37: 7691, 38: 7688,
    39: 2408, 40: 2400, 41: 2405, 42: 2481, 43: 6660, 44: 6650, 45: 6654, 46: 6649, 47: 6657,
    48: 6000, 49: 6000, 50: 5880, 51: 3848, 52: 3851, 53: 3850, 54: 3852,
    55: 10299, 56: 4017, 57: 3494, 58: 19294, 59: 6088, 60: 14190, 61: 5799, 62: 4872, 63: 27047,
    64: 8753, 65: 5562, 66: 6364, 67: 6950, 70: 9595, 72: 7008, 77: 9940, 81: 14060,
}

CERTIFIED_OPTIMAL = {72, 77, 81}
UNVERIFIED_CLAIMS = {63: 27050}

GSET_IDS = sorted(BKS)
assert len(GSET_IDS) == 71
