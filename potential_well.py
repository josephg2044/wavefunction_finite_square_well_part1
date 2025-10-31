# Joseph George and Sujoge Dua
# Pd. 6
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

m_e = 511000.0
hbar = 1240.0 / (2.0 * np.pi)
V_0 = 5.0
a = 0.75
x_0 = -2 * a
x_f = 2 * a
x_interval = np.linspace(x_0, x_f, 1000)
E_interval = np.linspace(0.01, V_0 - 0.001, 1000)


def V_fsw(x):
    if abs(x) <= a: return 0.0
    else: return V_0


def V_gaussian(x):
    return V_0 * (1 - np.exp(-x**2))


def schrodinger(x, y, E, V):
    psi = y[0]
    dpsi_dx = y[1]
    ddpsi_dx2 = (2.0 * m_e / (hbar**2)) * (V(x) - E) * psi
    return [dpsi_dx, ddpsi_dx2]


def shoot(energy, V, slope=0.001):
    sol = solve_ivp(fun=lambda xx, yy: schrodinger(xx, yy, energy, V),
                    t_span=(x_0, x_f),
                    y0=[0.0, slope],
                    dense_output=True,
                    rtol=1e-8,
                    atol=1e-12)
    return sol.sol(x_f)[0]


def compute_wavefunc(energy, V, slope=0.001):
    sol = solve_ivp(fun=lambda xx, yy: schrodinger(xx, yy, energy, V),
                    t_span=(x_0, x_f),
                    y0=[0.0, slope],
                    dense_output=True,
                    rtol=1e-8,
                    atol=1e-12)
    return sol.sol(x_interval)[0]


def plot_wavefunc(E_n, V):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, E_i in enumerate(E_n):
        psi = compute_wavefunc(E_i, V)
        prob = psi**2
        dx = x_interval[1] - x_interval[0]

        norm_factor = np.sqrt(np.sum(prob) * dx)
        psi_normalized = psi / norm_factor
        prob_normalized = psi_normalized**2

        inside_indices = np.where(np.abs(x_interval) <= a)
        prob_inside = np.sum(prob_normalized[inside_indices]) * dx
        prob_outside = 1.0 - prob_inside

        print(f"n={i + 1}: E = {E_i:.3f} eV")
        print(f"\tP_inside = {prob_inside:.4f}\n\tP_outside = {prob_outside:.4f}")

        ax = axes[i]
        ax.plot(x_interval, prob_normalized, label=f'|psi|^2, E_{i}={E_i:.3f} eV')

        ax.axvline(-a, color='k', linestyle='--', alpha=0.5)
        ax.axvline(+a, color='k', linestyle='--', alpha=0.5)
        ax.set_title(f'n={i + 1}, E={E_i:.3f} eV\nProb. inside={prob_inside:.3f}')
        ax.set_xlabel('x (nm)')
        ax.set_ylabel('Probability Density')

    plt.tight_layout()
    plt.show()


def solve(V):
    E_n = []
    prev = shoot(E_interval[0], V)

    for i in range(1, len(E_interval)):
        current = shoot(E_interval[i], V)
        if current * prev < 0.0:
            E_low = E_interval[i - 1]
            E_high = E_interval[i]
            E_bound = brentq(lambda EE: shoot(EE, V), E_low, E_high)
            E_n.append(E_bound)
            if len(E_n) >= 6: break
        prev = current
    return E_n


def main():
    print("Finite Square Well")
    E_fsw = solve(V_fsw)
    plot_wavefunc(E_fsw, V_fsw)

    print("Inverted Guassian Well")
    E_gaussian = solve(V_gaussian)
    plot_wavefunc(E_gaussian, V_gaussian)


if __name__ == "__main__":
    main()
