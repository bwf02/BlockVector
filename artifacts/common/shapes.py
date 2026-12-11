"""Standard benchmark shapes and sparsity configurations for BlockVector paper sections."""

BERT_KS = [768, 1536, 3072, 6144, 9216, 12288]

SUITES = {
    "bert_base": {
        "v": 128,
        "shapes": [(768, k, 4096) for k in BERT_KS],
        "sparsities": [(0.50, 4), (0.75, 8), (0.80, 10), (0.90, 20)],
    },
    "bert_large": {
        "v": 128,
        "shapes": [(1024, k, 4096) for k in BERT_KS],
        "sparsities": [(0.50, 4), (0.75, 8), (0.80, 10), (0.90, 20)],
    },
    "opt_30b": {
        "v": 128,
        "shapes": [
            (m, k, n)
            for (m, k) in [(7168, 7168), (7168, 28672), (28672, 7168)]
            for n in [128, 256, 512, 1024]
        ],
        "sparsities": [(0.75, 8), (0.80, 10), (0.90, 20)],
    },
    "dlmc": {
        "v": 64,
        "shapes": [
            (m, k, n)
            for (m, k) in [
                (256, 1024),
                (512, 4608),
                (1024, 512),
                (256, 2304),
                (512, 2048),
                (2048, 1024),
                (512, 1024),
            ]
            for n in [256, 512]
        ],
        "sparsities": [(0.50, 4), (0.75, 8), (0.80, 10), (0.90, 20)],
    },
}

ABLATION_SHAPES = [
    ("BERT-large-50", 1024, 4096, 4096, 128, 0.50, 4),
    ("BERT-large-75", 1024, 4096, 4096, 128, 0.75, 8),
    ("BERT-large-90", 1024, 3840, 4096, 128, 0.90, 20),
    ("Square-50",     4096, 4096, 4096, 128, 0.50, 4),
    ("OPT-30B-90",    7168, 28160, 1024, 128, 0.90, 20),
]


def align_k(k: int, mm_row: int) -> int:
    lcm = 64 if mm_row in (4, 8) else 320
    return max(lcm, (k // lcm) * lcm)
