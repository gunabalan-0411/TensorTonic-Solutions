import numpy as np

def positional_encoding(seq_len, d_model, base=10000.0):
    """
    Return PE of shape (seq_len, d_model) using sin/cos formulation.
    Odd d_model -> last column is sin.
    """
    # positions: (seq_len, 1)
    pos = np.arange(seq_len, dtype=float)[:, np.newaxis]

    # dimension indices: (1, d_model)
    dim = np.arange(d_model, dtype=float)[np.newaxis, :]

    # compute denominator exponent: 2*(i//2)/d_model
    exponent = (2 * (dim // 2)) / d_model

    # compute angle rates
    angle_rates = pos / (base ** exponent)

    # allocate output
    pe = np.empty((seq_len, d_model), dtype=float)

    # apply sin to even columns
    pe[:, 0::2] = np.sin(angle_rates[:, 0::2])

    # apply cos to odd columns
    pe[:, 1::2] = np.cos(angle_rates[:, 1::2])

    return pe