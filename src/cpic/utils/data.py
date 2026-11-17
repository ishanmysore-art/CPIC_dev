import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler


class PastFutureDataset(Dataset):
    """
    Dataset for past and future time series data.

    Parameters
    ----------
    ts_list : list of numpy.ndarray
        List of time series arrays, each of shape (T_i, N),
        where T_i is the length of the series and N is the number of variables.
    window_size : int
        Length of the past and future windows (in time steps).

    Notes
    -----
    Windows are built lazily in ``__getitem__`` so memory stays O(sum_i T_i * N)
    instead of materializing all (past, future) pairs (which was O(num_windows * W * N)).
    """

    def __init__(self, ts_list, window_size):
        self.window_size = int(window_size)
        if self.window_size <= 0:
            raise ValueError("window_size must be positive")

        self.ts_list = [np.asarray(ts) for ts in ts_list]
        self._segments = []
        cum = 0
        for ts in self.ts_list:
            T, N = ts.shape
            nw = T - 2 * self.window_size
            if nw <= 0:
                raise ValueError(
                    f"Each series needs length > 2*window_size; got T={T}, window_size={self.window_size}"
                )
            self._segments.append({"ts": ts, "base": cum, "nw": nw})
            cum += nw
        self._len = cum

        self._init_batching()

    def _init_batching(self):
        """
        Prepare the vectorized ``get_batch`` path (WS6).

        All series are viewed as one [sum_i T_i, N] array so a whole minibatch is
        one fancy-indexing gather. With one series (the usual case) this is the
        caller's array itself (no copy). With several, they are concatenated once
        and ``ts_list`` is re-pointed at views of that buffer, so the dataset still
        holds one copy of the data. Series whose dtypes or feature shapes differ
        cannot share a buffer; then ``supports_batching`` is False and loaders fall
        back to per-item ``__getitem__``.
        """
        self._data = None
        self._window_starts = None
        same_layout = all(ts.dtype == self.ts_list[0].dtype and ts.shape[1:] == self.ts_list[0].shape[1:]
                          for ts in self.ts_list)
        if not same_layout:
            return
        if len(self.ts_list) == 1:
            self._data = self.ts_list[0]
            return  # window idx starts at row idx
        self._data = np.concatenate(self.ts_list, axis=0)
        starts, row = [], 0
        for k, seg in enumerate(self._segments):
            T = seg["ts"].shape[0]
            seg["ts"] = self.ts_list[k] = self._data[row : row + T]
            starts.append(row + np.arange(seg["nw"], dtype=np.int64))
            row += T
        self._window_starts = np.concatenate(starts)

    @property
    def supports_batching(self):
        return self._data is not None

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        if idx < 0 or idx >= self._len:
            raise IndexError(idx)
        W = self.window_size
        for seg in self._segments:
            if idx < seg["base"] + seg["nw"]:
                i = idx - seg["base"]
                ts = seg["ts"]
                return ts[i : i + W], ts[i + W : i + 2 * W]
        raise IndexError(idx)

    def get_batch(self, indices):
        """
        Vectorized equivalent of ``[self[i] for i in indices]`` followed by stacking.

        Returns ``(past, future)``, each a contiguous array of shape
        [len(indices), window_size, N] with the series dtype, holding exactly the
        windows ``__getitem__`` returns, in the order of ``indices``.
        """
        if not self.supports_batching:
            raise RuntimeError("Series differ in dtype or feature shape; use __getitem__.")
        idx = np.asarray(indices, dtype=np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= self._len):
            raise IndexError(f"indices out of range [0, {self._len})")
        starts = idx if self._window_starts is None else self._window_starts[idx]
        W = self.window_size
        rows = starts[:, None] + np.arange(W, dtype=np.int64)  # [B, W] row indices of the past window
        return self._data[rows], self._data[rows + W]


class _BatchedView(Dataset):
    """Map-style view whose items are whole minibatches: view[list_of_indices] -> (past, future)."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, indices):
        return self.dataset.get_batch(indices)


def _batch_to_tensors(batch):
    past, future = batch
    return torch.from_numpy(past), torch.from_numpy(future)


# Set to False to force the original per-item DataLoader (used by the WS6 parity
# tests and by the benchmark's "before" arm).
VECTORIZED_BATCHES = True


def make_past_future_loader(dataset, batch_size, shuffle):
    """
    Minibatch loader over a past/future dataset, equivalent to
    ``DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)``.

    For a ``PastFutureDataset`` it gathers each minibatch with one vectorized
    ``get_batch`` call instead of ``batch_size`` ``__getitem__`` calls plus a
    collate. The order of windows is unchanged for a given seed: the indices come
    from the same ``RandomSampler``/``SequentialSampler`` + ``BatchSampler``
    that ``DataLoader(shuffle=...)`` builds internally, and the loader draws from
    the global torch RNG at the same points. The tensors have the same values,
    dtype and shape as the default collate produces.

    Any other dataset (or ``VECTORIZED_BATCHES = False``) gets the plain DataLoader.
    """
    if not (VECTORIZED_BATCHES and getattr(dataset, "supports_batching", False)):
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(_BatchedView(dataset), batch_size=None,
                      sampler=BatchSampler(sampler, batch_size, drop_last=False),
                      collate_fn=_batch_to_tensors)


class InputOutputPastFutureDataset(Dataset):
    """
    Dataset for multi-input / single-output (MISO) systems.

    Unlike :class:`PastFutureDataset`, which draws both windows from a single
    time series, this pairs two distinct series per trial: the *past* window is
    taken from an input series and the *future* window from a (possibly
    differently-dimensioned) output series. This is the natural setup for
    capturing the I/O complexity of, e.g., a single neuron whose many-dimensional
    input spike train drives a one-dimensional output spike train.

    Parameters
    ----------
    input_list : list of numpy.ndarray
        Input time series, each of shape (T_i, N_in).
    output_list : list of numpy.ndarray
        Output time series, each of shape (T_i, N_out). Must match ``input_list``
        in length and in per-trial number of time steps T_i (N_out may differ
        from N_in).
    window_size : int
        Length of the past (input) and future (output) windows (in time steps).

    Notes
    -----
    For trial ``k``, ``__getitem__`` returns ``(input_k[i:i+W], output_k[i+W:i+2W])``
    so the model predicts the *next* output window from the *current* input
    window. Windows are built lazily so memory stays O(sum_i T_i * N) rather than
    materializing all pairs.

    Because ``N_out`` may differ from ``N_in``, this dataset is intended for
    ``predictive_space="observation"`` (the future is used raw, never encoded).
    Pass explicit ``critic_params`` to ``CPIC`` (e.g. ``{"x_dim": T*ydim,
    "y_dim": T*N_out, "hidden_dim": ...}``) so the predictive critic/baseline are
    sized for the output dimension rather than the input dimension.
    """

    def __init__(self, input_list, output_list, window_size):
        self.window_size = int(window_size)
        if self.window_size <= 0:
            raise ValueError("window_size must be positive")
        if len(input_list) != len(output_list):
            raise ValueError(
                f"input_list and output_list must have the same number of trials; "
                f"got {len(input_list)} and {len(output_list)}"
            )

        self.input_list = [np.asarray(ts) for ts in input_list]
        self.output_list = [np.asarray(ts) for ts in output_list]
        self._segments = []
        cum = 0
        for k, (inp, out) in enumerate(zip(self.input_list, self.output_list)):
            T_in = inp.shape[0]
            T_out = out.shape[0]
            if T_in != T_out:
                raise ValueError(
                    f"Trial {k}: input and output must have the same number of time steps; "
                    f"got T_in={T_in}, T_out={T_out}"
                )
            nw = T_in - 2 * self.window_size
            if nw <= 0:
                raise ValueError(
                    f"Trial {k}: each series needs length > 2*window_size; "
                    f"got T={T_in}, window_size={self.window_size}"
                )
            self._segments.append({"inp": inp, "out": out, "base": cum, "nw": nw})
            cum += nw
        self._len = cum

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        if idx < 0 or idx >= self._len:
            raise IndexError(idx)
        W = self.window_size
        for seg in self._segments:
            if idx < seg["base"] + seg["nw"]:
                i = idx - seg["base"]
                return seg["inp"][i : i + W], seg["out"][i + W : i + 2 * W]
        raise IndexError(idx)
