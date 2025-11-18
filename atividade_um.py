import time
import random

try:
	import numpy as np
except Exception:
	np = None


def matmul_pure(A, B):
	"""Multiplicação de matrizes usando listas de Python (i, k, j)."""
	n = len(A)
	if n == 0:
		return []
	p = len(A[0])
	m = len(B[0])
	C = [[0.0] * m for _ in range(n)]
	for i in range(n):
		Ai = A[i]
		Ci = C[i]
		for k in range(p):
			aik = Ai[k]
			if not aik:
				continue
			Bk = B[k]
			for j in range(m):
				Ci[j] += aik * Bk[j]
	return C


def makelist(n, m, seed=0):
	random.seed(seed)
	return [[random.random() for _ in range(m)] for _ in range(n)]


def main():
	# Valor fixo conforme solicitado
	N = 10000

	if np is None:
		print('NumPy não está disponível.')
		return

	A_np = np.random.RandomState(42).random_sample((N, N))
	B_np = np.random.RandomState(43).random_sample((N, N))

	t0 = time.perf_counter()
	_ = A_np @ B_np
	t1 = time.perf_counter()
	tn = t1 - t0

	print(f'NumPy: {tn:.6f} s')


if __name__ == '__main__':
	main()
