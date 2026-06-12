"""Shared correctness shapes for memory-bound row kernels."""

RMSNORM_SHAPES = [
    (1, 17),
    (4, 128),
    (8, 513),
    (2, 3, 777),
    (3, 2049),
    (2, 4097),
]

SOFTMAX_SHAPES = [
    (1, 31),
    (6, 256),
    (5, 777),
    (2, 3, 1025),
    (3, 2049),
    (2, 4097),
]
