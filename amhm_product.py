import json
import numbers

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp

class AMHMProduction:
    __slots__ = ('_d', '_gamma', '_hbar', '_tau_0', '_C', '_beta', '_a',
                 '_phi', '_psi', '_sqrt5', '_fib', '_fib_clock', '_I',
                 '_M', '_L', '_LdL', '_H', '_Heff', '_P', '_config')

    def __init__(self, d=64, gamma=0.1, hbar=1.0, tau_0=1.0, C=0.0, beta=1.0, a=-0.1):
        if isinstance(d, bool) or not isinstance(d, numbers.Integral) or d < 5:
            raise ValueError("d must be an integer of at least 5")
        for name, value in {'gamma': gamma, 'hbar': hbar, 'tau_0': tau_0,
                            'C': C, 'beta': beta, 'a': a}.items():
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        if gamma < 0 or hbar <= 0 or tau_0 <= 0:
            raise ValueError("gamma must be nonnegative and hbar and tau_0 must be positive")
        d = int(d)
        gamma, hbar, tau_0, C, beta, a = map(float, (gamma, hbar, tau_0, C, beta, a))
        self._config = {'d': d, 'gamma': gamma, 'hbar': hbar, 'tau_0': tau_0,
                        'C': C, 'beta': beta, 'a': a}
        self._d = d
        self._gamma = gamma
        self._hbar = hbar
        self._tau_0 = tau_0
        self._C = C
        self._beta = beta
        self._a = a
        self._sqrt5 = np.sqrt(5.0)
        self._phi = (1.0 + self._sqrt5) * 0.5
        self._psi = (1.0 - self._sqrt5) * 0.5
        self._fib = self._gen_fib()
        with np.errstate(over='ignore'):
            self._fib_clock = self._fib * self._tau_0
        if not np.all(np.isfinite(self._fib_clock)):
            raise ValueError("d and tau_0 produce an overflowing Fibonacci clock")
        self._I = sparse.identity(d, format='csr', dtype=complex)
        self._M = self._build_mirror()
        self._L = self._build_lheal(gamma)
        self._LdL = (self._L.conj().T @ self._L).tocsr()
        self._H = self._build_htotal()
        self._Heff = (self._H - 0.5j * self._hbar * self._LdL).tocsr()
        self._P = self._build_parity()

    def _gen_fib(self):
        values = []
        a, b = 0, 1
        for _ in range(self._d):
            values.append(a)
            a, b = b, a + b
        try:
            return np.asarray(values, dtype=float)
        except OverflowError as exc:
            raise ValueError("d is too large for the floating-point Fibonacci clock") from exc

    def _build_mirror(self):
        return sparse.csr_matrix((np.ones(self._d),
                                  (np.arange(self._d), np.arange(self._d - 1, -1, -1))),
                                 shape=(self._d, self._d))

    def _build_lheal(self, gamma):
        rows = np.array([0, 1, 0])
        cols = np.array([2, 3, 4])
        data = np.full(3, np.sqrt(gamma), dtype=complex)
        return sparse.csr_matrix((data, (rows, cols)), shape=(self._d, self._d))

    def _build_htotal(self):
        return (sparse.diags(np.ones(self._d - 1), 1) +
                sparse.diags(np.ones(self._d - 1), -1)).astype(complex).tocsr()

    def _build_parity(self):
        return sparse.diags((-1.0) ** np.arange(self._d)).astype(complex).tocsr()

    def mirror(self, S):
        return self._C - S[::-1]

    def fold(self, S):
        return S + self.mirror(S)

    def conserve(self, S):
        return np.sum(self.fold(S))

    def anti_cascade_metric(self, S):
        return np.linalg.norm(self.fold(S))

    def fib_clock(self, t):
        diffs = np.abs(t - self._fib_clock)
        return np.exp(-diffs ** 2 / 1e-6)

    def fermison(self, n):
        s = np.zeros(self._d, dtype=complex)
        s[n % self._d] = 1.0
        return s

    def fermison_batch(self, indices):
        idx = np.asarray(indices) % self._d
        S = np.zeros((len(idx), self._d), dtype=complex)
        S[np.arange(len(idx)), idx] = 1.0
        return S

    def limit_cycle(self, z0, n_steps=500):
        z = complex(z0)
        for _ in range(n_steps):
            z = np.exp((self._a + 1j * self._beta) * z)
        return z

    def limit_cycle_batch(self, z0_array, n_steps=500):
        z = np.asarray(z0_array, dtype=complex).copy()
        for _ in range(n_steps):
            z = np.exp((self._a + 1j * self._beta) * z)
        return z

    def _lindblad_rhs(self, t, rho_flat):
        rho = rho_flat.reshape(self._d, self._d)
        comm = self._H @ rho - rho @ self._H
        diss = self._L @ rho @ self._L.conj().T - 0.5 * (self._LdL @ rho + rho @ self._LdL)
        drho = (-1j / self._hbar) * comm + diss
        return drho.flatten()

    def _density(self, rho):
        rho = np.asarray(rho, dtype=complex)
        if rho.shape != (self._d, self._d) or not np.all(np.isfinite(rho)):
            raise ValueError(f"rho must be a finite ({self._d}, {self._d}) matrix")
        if (not np.allclose(rho, rho.conj().T, atol=1e-10, rtol=0)
                or not np.isclose(np.trace(rho), 1.0, atol=1e-10, rtol=0)
                or np.linalg.eigvalsh(rho).min() < -1e-10):
            raise ValueError("rho must be Hermitian, positive semidefinite, and have trace 1")
        return rho

    @staticmethod
    def _steps(n_steps, dt):
        if isinstance(n_steps, bool) or not isinstance(n_steps, numbers.Integral) or n_steps < 0:
            raise ValueError("n_steps must be a nonnegative integer")
        if isinstance(dt, bool) or not isinstance(dt, numbers.Real) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a finite positive number")

    def evolve_accurate(self, rho0, t_end=1.0, n_points=100, rtol=1e-8, atol=1e-10):
        rho0 = self._density(rho0)
        if isinstance(n_points, bool) or not isinstance(n_points, numbers.Integral) or n_points < 1:
            raise ValueError("n_points must be a positive integer")
        for name, value, allow_zero in [('t_end', t_end, True), ('rtol', rtol, False), ('atol', atol, False)]:
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not np.isfinite(value) or value < 0 or (not allow_zero and value == 0)):
                raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
        if t_end == 0 or n_points == 1:
            return np.repeat(rho0[None, :, :], n_points, axis=0)
        y0 = rho0.flatten()
        t_eval = np.linspace(0.0, t_end, n_points)
        sol = solve_ivp(self._lindblad_rhs, (0.0, t_end), y0,
                        t_eval=t_eval, method='RK45', rtol=rtol, atol=atol)
        if not sol.success or not np.all(np.isfinite(sol.y)):
            raise RuntimeError(f"evolution failed: {sol.message}")
        return sol.y.T.reshape(-1, self._d, self._d)

    def evolve_fast(self, rho0, n_steps=1000, dt=0.001):
        self._steps(n_steps, dt)
        rho = self._density(rho0).copy()
        H = self._H
        L = self._L
        LdL = self._LdL
        inv_h = -1j / self._hbar
        for _ in range(n_steps):
            comm = H @ rho - rho @ H
            diss = L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
            rho = rho + dt * (inv_h * comm + diss)
            if not np.all(np.isfinite(rho)):
                raise FloatingPointError("evolution produced non-finite values; reduce dt or n_steps")
        return rho

    def evolve_batch(self, states, n_steps=1000, dt=0.001):
        self._steps(n_steps, dt)
        S = np.asarray(states, dtype=complex)
        if (S.ndim != 2 or S.shape[1] != self._d or not np.all(np.isfinite(S))
                or not np.allclose(np.sum(np.abs(S) ** 2, axis=1), 1.0, atol=1e-10, rtol=0)):
            raise ValueError(f"states must be normalized finite vectors with shape (n, {self._d})")
        rhos = np.einsum('bi,bj->bij', S, S.conj())
        H = self._H.toarray()
        L = self._L.toarray()
        LdL = self._LdL.toarray()
        Lc = L.conj().T
        inv_h = -1j / self._hbar
        for _ in range(n_steps):
            comm = H @ rhos - rhos @ H
            LrL = L @ rhos @ Lc
            anti = LdL @ rhos + rhos @ LdL
            rhos = rhos + dt * (inv_h * comm + LrL - 0.5 * anti)
            if not np.all(np.isfinite(rhos)):
                raise FloatingPointError("evolution produced non-finite values; reduce dt or n_steps")
        return rhos

    def evolve_multi_gamma(self, gammas, rho0, n_steps=1000, dt=0.001):
        self._steps(n_steps, dt)
        rho0 = self._density(rho0)
        gammas = np.asarray(gammas)
        if (gammas.ndim != 1 or np.iscomplexobj(gammas)
                or not np.issubdtype(gammas.dtype, np.number)
                or not np.all(np.isfinite(gammas)) or np.any(gammas < 0)):
            raise ValueError("gammas must be a one-dimensional array of finite nonnegative numbers")
        results = []
        for g in gammas:
            L = self._build_lheal(g)
            LdL = (L.conj().T @ L).tocsr()
            H = self._H
            rho = np.asarray(rho0, dtype=complex).copy()
            for _ in range(n_steps):
                comm = H @ rho - rho @ H
                diss = L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
                rho = rho + dt * ((-1j / self._hbar) * comm + diss)
                if not np.all(np.isfinite(rho)):
                    raise FloatingPointError("evolution produced non-finite values; reduce dt or n_steps")
            results.append(rho)
        return np.asarray(results, dtype=complex).reshape(-1, self._d, self._d)

    def purity(self, rho):
        return np.real(np.trace(rho @ rho))

    def purity_batch(self, rhos):
        return np.einsum('bij,bji->b', rhos, rhos).real

    def fidelity(self, rho, target):
        return np.real(np.trace(rho @ target))

    def entropy(self, rho):
        eig = np.linalg.eigvalsh(rho)
        eig = eig[eig > 1e-12]
        return -np.sum(eig * np.log(eig))

    def entropy_batch(self, rhos):
        eig = np.linalg.eigvalsh(rhos)
        positive = eig > 1e-12
        terms = np.zeros_like(eig)
        terms[positive] = eig[positive] * np.log(eig[positive])
        return -np.sum(terms, axis=-1)

    def fermion_number(self, rho):
        return np.real(np.trace(rho @ self._P))

    def fermion_number_batch(self, rhos):
        return np.einsum('bij,ji->b', rhos, self._P.toarray()).real

    def stabilizer(self, rho):
        return np.real(np.trace(rho @ self._M))

    def trace_distance(self, rho, sigma):
        diff = rho - sigma
        eig = np.linalg.eigvalsh(diff @ diff.conj().T)
        return 0.5 * np.sum(np.sqrt(np.clip(eig, 0.0, None)))

    def commutator_norm(self):
        return np.linalg.norm((self._H @ self._M - self._M @ self._H).toarray())

    def heff_eigenvalues(self):
        return np.linalg.eigvals(self._Heff.toarray())

    def spectral_gap(self):
        eig = np.sort(np.real(np.linalg.eigvals(self._Heff.toarray())))
        return eig[1] - eig[0]

    def spectral_abscissa(self):
        return np.max(np.real(np.linalg.eigvals(self._Heff.toarray())))

    def trace_preservation_error(self, rho):
        return np.abs(np.trace(rho) - 1.0)

    def hermiticity_error(self, rho):
        return np.linalg.norm(rho - rho.conj().T)

    def positivity_min_eigenvalue(self, rho):
        return np.min(np.linalg.eigvalsh(rho))

    def diagnostics(self, rho):
        return {
            'purity': self.purity(rho),
            'entropy': self.entropy(rho),
            'fermion_number': self.fermion_number(rho),
            'stabilizer': self.stabilizer(rho),
            'trace': np.trace(rho).real,
            'trace_error': self.trace_preservation_error(rho),
            'hermiticity_error': self.hermiticity_error(rho),
            'min_eigenvalue': self.positivity_min_eigenvalue(rho)
        }

    def diagnostics_batch(self, rhos):
        return {
            'purity': self.purity_batch(rhos),
            'entropy': self.entropy_batch(rhos),
            'fermion_number': self.fermion_number_batch(rhos)
        }

    def fibonacci_series(self, n_terms):
        self._check_fibonacci_terms(n_terms)
        values = []
        a, b = 0, 1
        for _ in range(n_terms):
            values.append(a)
            a, b = b, a + b
        dtype = object if values and values[-1] > np.iinfo(np.int64).max else np.int64
        return np.asarray(values, dtype=dtype)

    def _check_fibonacci_terms(self, n_terms):
        if (isinstance(n_terms, bool) or not isinstance(n_terms, numbers.Integral)
                or not 0 <= n_terms <= self._d):
            raise ValueError("n_terms must be an integer between 0 and d")

    def fibonacci_ratio(self, n_terms):
        self._check_fibonacci_terms(n_terms)
        f = self._fib[:n_terms]
        return f[2:] / f[1:-1]

    def golden_ratio_convergence(self, n_terms):
        return np.abs(self.fibonacci_ratio(n_terms) - self._phi)

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'config': self._config}, f, allow_nan=False, indent=2)
        return path

    @classmethod
    def load(cls, path):
        with open(path, 'r', encoding='utf-8') as f:
            state = json.load(f)
        if (not isinstance(state, dict) or set(state) != {'config'}
                or not isinstance(state['config'], dict)
                or set(state['config']) != {'d', 'gamma', 'hbar', 'tau_0', 'C', 'beta', 'a'}):
            raise ValueError("invalid AMHM configuration file")
        return cls(**state['config'])

    def clone(self, **overrides):
        cfg = dict(self._config)
        cfg.update(overrides)
        return AMHMProduction(**cfg)

    def reconfigure(self, **overrides):
        cfg = dict(self._config)
        cfg.update(overrides)
        replacement = type(self)(**cfg)
        for name in self.__slots__:
            setattr(self, name, getattr(replacement, name))
        return self

    def state_to_density(self, state):
        s = np.asarray(state, dtype=complex)
        return np.outer(s, s.conj())

    def state_batch_to_density(self, states):
        S = np.asarray(states, dtype=complex)
        return np.einsum('bi,bj->bij', S, S.conj())

    def expected_energy(self, rho):
        return np.real(np.trace(rho @ self._H.toarray()))

    def expected_energy_batch(self, rhos):
        return np.einsum('bij,ji->b', rhos, self._H.toarray()).real

    def effective_energy(self, rho):
        return np.real(np.trace(rho @ self._Heff.toarray()))

    def entropy_production(self, rhos):
        return np.diff(self.entropy_batch(rhos))

    def mirror_state(self, state):
        return self._M @ np.asarray(state, dtype=complex)

    def parity_state(self, state):
        return self._P @ np.asarray(state, dtype=complex)
