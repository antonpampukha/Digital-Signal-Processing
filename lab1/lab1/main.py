import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons
from scipy.integrate import quad


# Функція для обчислення функції
def f_exact(x, n):
    return (x ** n) * np.exp(-(x ** 2) / n)


def get_domain(n):
    """Повертає період T та межі інтегрування [a, b]."""
    return 2, -1, 1


# Функції для обчислення коефіцієнтів a_k та b_k
def calc_ak(n, k):
    T, a, b = get_domain(n)
    w0 = 2 * np.pi / T
    func = lambda x: f_exact(x, n) * np.cos(w0 * k * x)
    # limit=200 для кращої збіжності осцилюючих функцій (інтервал розбивається на більшу кількість підвідрізків)
    integral, _ = quad(func, a, b, limit=200)
    return (2 / T) * integral


def calc_bk(n, k):
    T, a, b = get_domain(n)
    w0 = 2 * np.pi / T
    func = lambda x: f_exact(x, n) * np.sin(w0 * k * x)
    integral, _ = quad(func, a, b, limit=200)
    return (2 / T) * integral


# Функція для обчислення наближення рядом Фур'є
def fourier_approx(x, n, N):
    T, _, _ = get_domain(n)
    w0 = 2 * np.pi / T

    a0 = calc_ak(n, 0)
    approx = a0 / 2

    for k in range(1, N + 1):
        approx += calc_ak(n, k) * np.cos(w0 * k * x) + calc_bk(n, k) * np.sin(w0 * k * x)

    return approx


def plot_results(n, N):
    T, a, b = get_domain(n)
    w0 = 2 * np.pi / T
    x_vals = np.linspace(a, b, 500)

    y_exact = [f_exact(x, n) for x in x_vals]
    y_approx = [fourier_approx(x, n, N) for x in x_vals]

    a_coeffs = [calc_ak(n, k) for k in range(N + 1)]
    b_coeffs = [calc_bk(n, k) for k in range(N + 1)]

    # --- Вікно 1: Основні результати ---
    fig1, axs = plt.subplots(3, 1, figsize=(10, 12))

    axs[0].plot(x_vals, y_exact, label='Оригінальна функція f(x)', color='black', linewidth=2)
    axs[0].plot(x_vals, y_approx, label=f'Наближення Фур\'є (N={N})', color='red', linestyle='--')
    axs[0].set_title("Часова область: Наближення функції")

    # Динамічний масштаб для часової області (додано відступ 0.2 зверху та знизу)
    y_min, y_max = min(y_exact), max(y_exact)
    axs[0].set_ylim(y_min - 0.2, y_max + 0.2)

    axs[0].legend()
    axs[0].grid(True)

    axs[1].stem(range(N + 1), a_coeffs, basefmt="b-")
    axs[1].set_title("Частотна область: Коефіцієнти a_k")
    axs[1].set_xlabel("Гармоніка (k)")
    axs[1].set_ylabel("Амплітуда")
    axs[1].grid(True)

    axs[2].stem(range(1, N + 1), b_coeffs[1:], basefmt="b-")
    axs[2].set_title("Частотна область: Коефіцієнти b_k")
    axs[2].set_xlabel("Гармоніка (k)")
    axs[2].set_ylabel("Амплітуда")
    axs[2].grid(True)

    fig1.tight_layout()

    # --- Вікно 2: Інтерактивний графік гармонік ---
    fig2, ax_harmonics = plt.subplots(figsize=(10, 6))
    plt.subplots_adjust(left=0.25)  # Звільняємо місце зліва для кнопок

    lines = []
    labels = []

    # Нульова гармоніка
    a0 = a_coeffs[0]
    l0, = ax_harmonics.plot(x_vals, [a0 / 2] * len(x_vals), label='k=0 (постійна)', linestyle=':', color='black', lw=2)
    lines.append(l0)
    labels.append('k=0')

    # Інші гармоніки
    for k in range(1, N + 1):
        ak = a_coeffs[k]
        bk = b_coeffs[k]
        harmonic = ak * np.cos(w0 * k * x_vals) + bk * np.sin(w0 * k * x_vals)
        l, = ax_harmonics.plot(x_vals, harmonic, label=f'k={k}', alpha=0.7)
        lines.append(l)
        labels.append(f'k={k}')

    ax_harmonics.set_title("Окремі гармоніки ряду Фур'є")
    ax_harmonics.set_xlabel("x")
    ax_harmonics.set_ylabel("Амплітуда")
    ax_harmonics.grid(True)

    # Створення віджета CheckButtons
    rax = plt.axes([0.05, 0.1, 0.12, 0.8])
    visibility = [True] * len(labels)
    check = CheckButtons(rax, labels, visibility)

    def toggle_visibility(label):
        index = labels.index(label)
        lines[index].set_visible(not lines[index].get_visible())
        fig2.canvas.draw_idle()

    check.on_clicked(toggle_visibility)

    plot_results.check = check

    plt.show()


#  Функція для оцінки відносної похибки
def calc_rmse_error(n, N):
    T, a, b = get_domain(n)

    # Інтеграл від квадрата різниці функцій
    error_func = lambda x: (f_exact(x, n) - fourier_approx(x, n, N)) ** 2

    error_integral, _ = quad(error_func, a, b, limit=200)

    # Ділимо на довжину інтервалу (b - a) і добуваємо корінь
    mse = error_integral / (b - a)
    return np.sqrt(mse)


#  Функція для зберігання результатів у файл
def save_results_to_file(n, N, filename="fourier_results.txt"):
    error = calc_rmse_error(n, N)

    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"--- Результати апроксимації рядом Фур'є ---\n")
        f.write(f"Номер студента (n): {n}\n")
        f.write(f"Порядок наближення (N): {N}\n")
        f.write(f"RMSE похибка: {error:.6f} ({error * 100:.2f}%)\n\n")

        f.write("Коефіцієнти:\n")
        a0 = calc_ak(n, 0)
        f.write(f"a_0 = {a0:.6f}\n")

        for k in range(1, N + 1):
            ak = calc_ak(n, k)
            bk = calc_bk(n, k)
            f.write(f"k={k}: a_{k} = {ak:.6f}, b_{k} = {bk:.6f}\n")


def main():
    n = 20
    N = 30

    print(f"Обчислення для n={n}, порядок N={N}...")

    save_results_to_file(n, N)
    print("Результати успішно збережено у файл 'fourier_results.txt'.")

    plot_results(n, N)


if __name__ == "__main__":
    main()
