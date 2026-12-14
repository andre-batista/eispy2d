
import pickle
import numpy as np

_DTYPE_CODE = {
    0: np.uint8,
    1: np.uint16,
    2: np.uint32,
    3: np.uint64
}


class BayesNetwork:

    N_IF_BINS = 80
    N_SF_BINS = 80
    N_CHI_BINS = 80

    IF_RANGE = (0.0, 1.0)
    SF_RANGE = (0.0, 1.0)
    CHI_RANGE = (0.0, 0.25)

    SF_NORMALIZE = "max"
    ALPHA = 0.1
    MIN_COUNT = 5
    DECISION = "mean"

    def __init__(self, n_if_bins=None, n_sf_bins=None, n_chi_bins=None,
                 if_range=None, sf_range=None, chi_range=None,
                 alpha=None, min_count=None, decision=None,
                 sf_normalize="keep", counts_dtype_code=0):

        if n_if_bins is not None:
            self.N_IF_BINS = n_if_bins
        if n_sf_bins is not None:
            self.N_SF_BINS = n_sf_bins
        if n_chi_bins is not None:
            self.N_CHI_BINS = n_chi_bins
        if if_range is not None:
            self.IF_RANGE = if_range
        if sf_range is not None:
            self.SF_RANGE = sf_range
        if chi_range is not None:
            self.CHI_RANGE = chi_range
        if alpha is not None:
            self.ALPHA = alpha
        if min_count is not None:
            self.MIN_COUNT = min_count
        if decision is not None:
            self.DECISION = decision
        if sf_normalize != "keep":
            self.SF_NORMALIZE = sf_normalize

        self.counts_dtype_code = counts_dtype_code

        if counts_dtype_code not in _DTYPE_CODE:
            raise ValueError("Invalid counts_dtype_code.")

        self.index_dtype_code = self._required_dtype_code(
            self.N_IF_BINS * self.N_SF_BINS * self.N_CHI_BINS - 1
        )

        self.counts = (
            np.empty(0, dtype=_DTYPE_CODE[counts_dtype_code]),
            np.empty(0, dtype=_DTYPE_CODE[self.index_dtype_code])
        )

        self.is_sparse = True
        self.n_instances = 0
        self._known_max = 0

    @staticmethod
    def _required_dtype_code(max_value):
        for code, dtype in _DTYPE_CODE.items():
            if max_value <= np.iinfo(dtype).max:
                return code
        raise OverflowError("Value exceeds uint64 capacity.")

    def _promote(self, required_max):
        code = self._required_dtype_code(required_max)

        if code <= self.counts_dtype_code:
            return

        self.counts_dtype_code = code

        self.counts = (
            self.counts[0].astype(_DTYPE_CODE[code]),
            self.counts[1]
        )

    def _update_index_dtype(self):
        max_index = (
            self.N_IF_BINS * self.N_SF_BINS * self.N_CHI_BINS - 1
        )

        code = self._required_dtype_code(max_index)

        if code != self.index_dtype_code:
            self.index_dtype_code = code
            self.counts = (
                self.counts[0],
                self.counts[1].astype(_DTYPE_CODE[code])
            )

    @staticmethod
    def _flat_index(i, s, k, n_sf, n_chi):
        return (i * n_sf + s) * n_chi + k



    def _sparse_update(self, flat):
        new_idx, increments = np.unique(
            flat, return_counts=True
        )

        values, indices = self.counts

        if len(indices):
            positions = np.searchsorted(indices, new_idx)

            existing = np.zeros(len(new_idx), dtype=np.uint64)

            valid = positions < len(indices)
            valid[valid] &= indices[positions[valid]] == new_idx[valid]

            existing[valid] = values[positions[valid]].astype(np.uint64)
        else:
            existing = np.zeros(len(new_idx), dtype=np.uint64)

        increments = increments.astype(np.uint64)

        required_max = int(
            (existing + increments).max()
        ) if len(new_idx) else 0

        self._promote(required_max)

        updated_values = existing + increments

        combined_idx = np.union1d(indices, new_idx)

        combined_values = np.zeros(
            len(combined_idx),
            dtype=_DTYPE_CODE[self.counts_dtype_code]
        )

        old_positions = np.searchsorted(combined_idx, indices)
        new_positions = np.searchsorted(combined_idx, new_idx)

        combined_values[old_positions] = values
        combined_values[new_positions] = updated_values

        self.counts = (
            combined_values,
            combined_idx.astype(_DTYPE_CODE[self.index_dtype_code])
        )

        self._known_max = max(self._known_max, required_max)

    def train(self, scf, idf, gs, gd, chi):
        """Train the Bayesian network using sparse count storage."""

        if not self.is_sparse:
            self.change_sparse(to_sparse=True)

        if_vals, sf_vals = self.pixel_features(scf, idf, gs)

        i = self._bin(if_vals, self.IF_RANGE, self.N_IF_BINS)
        s = self._bin(sf_vals, self.SF_RANGE, self.N_SF_BINS)
        k = self._bin(
            np.real(np.asarray(chi)).ravel(),
            self.CHI_RANGE,
            self.N_CHI_BINS
        )

        if not (len(i) == len(s) == len(k)):
            raise ValueError("Incompatible feature dimensions.")

        flat = self._flat_index(
            i, s, k, self.N_SF_BINS, self.N_CHI_BINS
        )

        self._sparse_update(flat)
        self.n_instances += 1

    @staticmethod
    def _bin(x, rng, n):
        """Get the bin index for each value in x, given the range and number of bins."""
        lo, hi = rng
        x = np.nan_to_num(np.asarray(x, dtype=float),
                          nan=lo, posinf=hi, neginf=lo)
        w = (hi - lo) if hi > lo else 1.0
        idx = np.floor((x - lo) / w * n).astype(int)
        return np.clip(idx, 0, n - 1)

    def pixel_features(self, scf, idf, gs):
        """
        Compute the contrast per pixel features (IF, SF) from the scattered field (using GS), incident field.
        """
        if gs is None:
            raise ValueError("gs is necessary for SF per pixel "
                             "(retroprojection of the scattered field).")
        scf = np.asarray(scf)
        idf = np.asarray(idf)
        gs = np.asarray(gs)
        G = gs if gs.shape[0] == scf.shape[0] else gs.T

        if_vals = np.abs(idf).mean(axis=1)                    # (N,)
        sf_vals = np.abs(G.conj().T @ scf).mean(axis=1)       # (N,)
        if self.SF_NORMALIZE == "max":
            sf_vals = sf_vals / (sf_vals.max() + 1e-30)
        return if_vals, sf_vals

    
    def posterior(self, scf, idf, gs):
        if self.n_instances == 0:
            raise RuntimeError("Network not trained yet.")

        if_vals, sf_vals = self.pixel_features(scf, idf, gs)

        i = self._bin(if_vals, self.IF_RANGE, self.N_IF_BINS)
        s = self._bin(sf_vals, self.SF_RANGE, self.N_SF_BINS)

        values, indices = self.counts

        n = len(i)
        nc = self.N_CHI_BINS

        c_joint = np.zeros((n, nc), dtype=np.float64)

        flat = (
            (i * self.N_SF_BINS + s) * nc
        )

        query = flat[:, None] + np.arange(nc)

        if len(indices):
            positions = np.searchsorted(indices, query)
            valid = positions < len(indices)

            matched = np.zeros_like(valid)
            matched[valid] = (
                indices[positions[valid]] == query[valid]
            )

            c_joint[matched] = values[
                positions[matched]
            ].astype(np.float64)

        c_if_all = np.zeros(
            (self.N_IF_BINS, nc), dtype=np.float64
        )
        c_sf_all = np.zeros(
            (self.N_SF_BINS, nc), dtype=np.float64
        )
        c_glob = np.zeros(nc, dtype=np.float64)

        if len(indices):
            k = indices % nc
            s_idx = (indices // nc) % self.N_SF_BINS
            i_idx = indices // (self.N_SF_BINS * nc)

            v = values.astype(np.float64)

            np.add.at(c_if_all, (i_idx, k), v)
            np.add.at(c_sf_all, (s_idx, k), v)
            np.add.at(c_glob, k, v)

        c_if = c_if_all[i]
        c_sf = c_sf_all[s]

        n_joint = c_joint.sum(axis=1)

        use_joint = (n_joint >= self.MIN_COUNT)[:, None]
        use_if = (c_if.sum(axis=1) >= self.MIN_COUNT)[:, None]
        use_sf = (c_sf.sum(axis=1) >= self.MIN_COUNT)[:, None]

        c = np.where(
            use_joint,
            c_joint,
            np.where(
                use_if,
                c_if,
                np.where(
                    use_sf,
                    c_sf,
                    c_glob[None, :]
                )
            )
        )

        c = c + self.ALPHA

        return c / c.sum(axis=1, keepdims=True)


    def solve_with_prob(self, scf, idf, gs=None, gd=None, res=None, rng=None):

        post = self.posterior(scf, idf, gs)
        n = post.shape[0]

        if res is None:
            side = int(round(np.sqrt(n)))
            res = (side, side)

        res = tuple(res)

        if np.prod(res) != n:
            raise ValueError("Resolution does not match the number of pixels.")

        if rng is None:
            rng = np.random.default_rng()

        if self.DECISION == "argmax":
            k = post.argmax(axis=1)
            chi = self.chi_centers[k]

        elif self.DECISION == "sample":
            cdf = np.cumsum(post, axis=1)
            u = rng.random((n, 1))
            k = (cdf < u).sum(axis=1)
            k = np.clip(k, 0, self.N_CHI_BINS - 1)
            chi = self.chi_centers[k]

        else:
            chi = post @ self.chi_centers

        k = self._bin(chi, self.CHI_RANGE, self.N_CHI_BINS)
        prob = post[np.arange(n), k]

        return scf, chi.reshape(res)

    def solve(self, scf, idf, gs=None, gd=None, res=None, rng=None):
        return self.solve_with_prob(
            scf, idf, gs, gd, res=res, rng=rng
        )



    def calibrate(self, if_vals, sf_vals, chi_vals, q=(0.5, 99.5)):
        self.IF_RANGE = tuple(np.percentile(if_vals, q))
        self.SF_RANGE = tuple(np.percentile(sf_vals, q))

        chi_vals = np.real(chi_vals)

        self.CHI_RANGE = (
            min(0.0, float(chi_vals.min())),
            float(chi_vals.max()) * 1.001 + 1e-12
        )

    def occupied_cells(self):
        if len(self.counts[1]) == 0:
            return 0

        indices = self.counts[1].astype(np.uint64)

        pixel_indices = indices // self.N_CHI_BINS

        return int(np.unique(pixel_indices).size)

    def change_sparse(self, to_sparse=True):
        if to_sparse:
            if self.is_sparse:
                return

            dense = self.counts

            i, j, k = np.nonzero(dense)
            values = dense[i, j, k]

            flat = (
                (i * self.N_SF_BINS + j) * self.N_CHI_BINS + k
            )

            self.counts = (
                values.astype(_DTYPE_CODE[self.counts_dtype_code]),
                flat.astype(_DTYPE_CODE[self.index_dtype_code])
            )

            self.is_sparse = True
            self._known_max = int(values.max()) if len(values) else 0

        elif not self.is_sparse:
            return
        else:
            raise RuntimeError(
                "Dense conversion is disabled. "
                "BayesNetwork operates exclusively in sparse mode."
            )

    def save(self, path):
        if not self.is_sparse:
            self.change_sparse(to_sparse=True)

        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @property
    def chi_centers(self):
        lo, hi = self.CHI_RANGE
        w = (hi - lo) / self.N_CHI_BINS
        return lo + (np.arange(self.N_CHI_BINS) + 0.5) * w

    @classmethod
    def load(cls, path):
        obj = cls()

        with open(path, "rb") as f:
            obj.__dict__.update(pickle.load(f))

        if not hasattr(obj, "counts_dtype_code"):
            obj.counts_dtype_code = 0

        if not hasattr(obj, "index_dtype_code"):
            obj.index_dtype_code = obj._required_dtype_code(
                obj.N_IF_BINS * obj.N_SF_BINS * obj.N_CHI_BINS - 1
            )

        if not getattr(obj, "is_sparse", False):
            obj.change_sparse(to_sparse=True)

        else:
            values, indices = obj.counts

            values = np.asarray(
                values, dtype=_DTYPE_CODE[obj.counts_dtype_code]
            )

            indices = np.asarray(
                indices, dtype=_DTYPE_CODE[obj.index_dtype_code]
            )

            if len(values) != len(indices):
                raise ValueError("Invalid sparse representation.")

            obj.counts = (values, indices)

            obj._known_max = (
                int(values.max()) if len(values) else 0
            )

        return obj
