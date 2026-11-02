"""Label corruption for the randomization test 
 "random" (default, matches the paper): a fraction rate of the labels
  is selected and each selected label is replaced by a label drawn uniformly
  at random from the set of classes. For binary labels this means roughly half
  of the selected labels keep their original value, so the *effective* fraction
  of changed labels is about rate / 2. At rate=1.0 the labels are
  completely random and carry no information about the features.

  "flip": a fraction rate of the labels is selected and each selected
  label is changed to a different class, so exactly round(rate * n)
  labels change. For binary labels rate=1.0 simply inverts every
  label, which is still perfectly learnable, so it is NOT a random-label test.
"""

import numpy as np


def corrupt_labels(y, rate, seed=0, mode="random"):
    """Return a corrupted copy of y.

    Parameters
    y : array-like of shape (n,)
        Original labels. The input is never modified.
    rate : float in [0, 1]
        Fraction of labels to corrupt.
    seed : int
        Seed for the random generator, so a given (rate, seed) pair always
        produces the same corruption.
    mode : {"random", "flip"}
        See the module docstring.
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate must be between 0 and 1, got {rate}")
    if mode not in ("random", "flip"):
        raise ValueError(f"mode must be 'random' or 'flip', got {mode!r}")

    y = np.asarray(y)
    y_new = y.copy()
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("y must contain at least two classes")

    rng = np.random.default_rng(seed)
    n_corrupt = int(round(rate * len(y)))
    if n_corrupt == 0:
        return y_new

    idx = rng.choice(len(y), size=n_corrupt, replace=False)

    if mode == "random":
        y_new[idx] = rng.choice(classes, size=n_corrupt)
    else:
        # Replace each selected label with a uniformly chosen different class.
        for i in idx:
            others = classes[classes != y[i]]
            y_new[i] = rng.choice(others)

    return y_new


def fraction_changed(y_original, y_corrupted):
    """Fraction of labels that differ between two label arrays."""
    return float(np.mean(np.asarray(y_original) != np.asarray(y_corrupted)))
