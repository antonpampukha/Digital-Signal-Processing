import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
import warnings

# Ігноруємо попередження про кількість підінтервалів на великих межах інтегрування
warnings.filterwarnings("ignore", category=UserWarning)


def f_signal(t, n=20):
    """
    Обчислення функції f(t) = t^((2n+1)/3) для n=20 -> t^(41/3).
    Використовуємо np.sign(t) * np.abs(t)**(41/3), щоб уникнути комплексних чисел
    при піднесенні від'ємного t до дробового степеня з непарним знаменником 3.
    """
    power = (2 * n + 1) / 3.0  # 41 / 3
    return np.sign(t) * (np.abs(t) ** power)


# 1. Підпрограма обчислення k-го члена інтегралу Фур'є для ІПФ
def fourier_integral_term(k, T, n=20, N=None):
    """
    Обчислює F(w_k) = Re F(w_k) + j * Im F(w_k) на інтервалі [-N, N],
    де w_k = 2 * pi * k / T.
    """
    if N is None:
        N = 100 * n  # За методичкою N = 100 * n = 2000

    w_k = 2 * np.pi * k / T

    if w_k == 0:
        # При k=0: cos(0) = 1, sin(0) = 0
        re_val, _ = quad(lambda t: f_signal(t, n), -N, N, limit=200)
        im_val = 0.0
    else:
        # Використовуємо weight='cos' та weight='sin' (метод Кленшоу-Кертіса),
        # який точно інтегрує швидко осцилюючі функції exp(-j * w_k * t)
        re_val, _ = quad(lambda t: f_signal(t, n), -N, N, weight='cos', wvar=w_k, limit=200)
        # Зверніть увагу на знак мінус у sin(-w_k * t) = -sin(w_k * t)
        sin_int, _ = quad(lambda t: f_signal(t, n), -N, N, weight='sin', wvar=w_k, limit=200)
        im_val = -sin_int

    # Очищення машинного шуму порядку 1e-16 відносно амплітуди для парної/непарної симетрії
    if abs(re_val) < 1e-12 * abs(im_val):
        re_val = 0.0

    return complex(re_val, im_val)


# 2. Підпрограма обчислення спектру амплітуд |F(w_k)|
def amplitude_spectrum(F_wk):
    """
    Обчислює модуль комплексного спектра: |F(w_k)| = sqrt(Re^2 + Im^2).
    """
    return np.sqrt(F_wk.real ** 2 + F_wk.imag ** 2)


# 3. Побудова графіків Re F(w_k) та |F(w_k)| для T = 4, 8, 16, 32, 64, 128
def plot_ipf_spectra(n=20, k_max=30, custom_N=None):
    T_values = [4, 8, 16, 32, 64, 128]
    N_bound = (100 * n) if custom_N is None else custom_N
    k_vals = np.arange(0, k_max + 1)

    # Вікно 1: Графіки дійсної частини Re F(w_k)
    fig_re, axs_re = plt.subplots(3, 2, figsize=(13, 10))
    fig_re.suptitle(f"Дійсна частина Re F(w_k) для n={n}, N={N_bound}", fontsize=14)

    # Вікно 2: Графіки спектру амплітуд |F(w_k)|
    fig_amp, axs_amp = plt.subplots(3, 2, figsize=(13, 10))
    fig_amp.suptitle(f"Спектр амплітуд |F(w_k)| для n={n}, N={N_bound}", fontsize=14)

    for idx, T in enumerate(T_values):
        row, col = divmod(idx, 2)
        w_vals = 2 * np.pi * k_vals / T

        re_list = []
        amp_list = []

        for k in k_vals:
            F_wk = fourier_integral_term(k, T, n=n, N=N_bound)
            re_list.append(F_wk.real)
            amp_list.append(amplitude_spectrum(F_wk))

        # Виведення перших 5 значень у консоль для звіту
        print(f"\n--- T = {T} (крок частоти dw = {2*np.pi/T:.4f} рад/с) ---")
        for i in range(min(5, len(k_vals))):
            print(f"k={k_vals[i]:2d} | w_k={w_vals[i]:6.3f} | Re={re_list[i]:10.3e} | |F(w_k)|={amp_list[i]:10.3e}")

        # Графік Re F(w_k)
        ax_r = axs_re[row, col]
        ax_r.stem(w_vals, re_list, basefmt="b-")
        ax_r.set_title(f"Re F(w_k) при T = {T}")
        ax_r.set_xlabel("Кутова частота w_k (рад/с)")
        ax_r.set_ylabel("Re F(w_k)")
        ax_r.grid(True)

        # Графік |F(w_k)|
        ax_a = axs_amp[row, col]
        ax_a.stem(w_vals, amp_list, linefmt="r-", markerfmt="ro", basefmt="k-")
        ax_a.set_title(f"Спектр амплітуд |F(w_k)| при T = {T}")
        ax_a.set_xlabel("Кутова частота w_k (рад/с)")
        ax_a.set_ylabel("|F(w_k)|")
        ax_a.grid(True)

    fig_re.tight_layout(rect=[0, 0, 1, 0.96])
    fig_amp.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def main():
    n = 20
    # Запуск за методичкою: N = 100 * n = 2000
    # Якщо потрібно перевірити графік на меншому інтервалі (як у ЛР 1), 2 параметр -> custom_N=1
    plot_ipf_spectra(n=n, k_max=25, custom_N=None)


if __name__ == "__main__":
    main()
