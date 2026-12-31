import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp

class AMHM:
    def __init__(self, d=64, gamma=0.1, hbar=1.0, tau_0=1.0, C=0.0, beta=1.0, a=-0.1):
        self.d = d
        self.gamma = gamma
        self.hbar = hbar
        self.tau_0 = tau_0
        self.C = C
        self.beta = beta
        self.a = a
        self.sqrt5 = np.sqrt(5.0)
        self.phi = (1.0 + self.sqrt5) * 0.5
        self.psi = (1.0 - self.sqrt5) * 0.5
        self.fib = self._gen_fib()
        self.fib_clock = self.fib * self.tau_0
        self.I = sparse.identity(d, format='csr', dtype=complex)
        self.M = self._build_mirror()
        self.L = self._build_lheal()
        self.LdL = (self.L.conj().T @ self.L).tocsr()
        self.H = self._build_htotal()
        self.Heff = (self.H - 1j * self.hbar * self.LdL).tocsr()
        self.P = self._build_parity()

    def _gen_fib(self):
        n = np.arange(self.d)
        return np.round((self.phi ** n - self.psi ** n) / self.sqrt5).real

    def _build_mirror(self):
        return sparse.csr_matrix(np.fliplr(np.eye(self.d)))

    def _build_lheal(self):
        rows = np.array([0, 1, 0])
        cols = np.array([2, 3, 4])
        data = np.full(3, np.sqrt(self.gamma), dtype=complex)
        return sparse.csr_matrix((data, (rows, cols)), shape=(self.d, self.d))

    def _build_htotal(self):
        return (sparse.diags(np.ones(self.d - 1), 1) +
                sparse.diags(np.ones(self.d - 1), -1)).astype(complex).tocsr()

    def _build_parity(self):
        return sparse.diags((-1.0) ** np.arange(self.d)).astype(complex).tocsr()

