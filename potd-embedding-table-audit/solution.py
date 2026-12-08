from typing import Tuple


def embedding_table_audit(v: int, d: int, b: int, tied: bool) -> Tuple[int, int]:
    """
    v: vocabulary size. d: embedding dimension. b: bytes per parameter.
    tied: True if input and output embeddings share weights.

    n_params = v*d if tied else 2*v*d.
    Return (n_params, n_params*b).
    """
    # TODO: compute parameter count based on tied, then bytes.
    if tied == True:
        return (v*d,v*d*b)
    else:
        return (2*v*d,2*v*d*b)
