import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# config 
n_qubits = 4          # number of qubits, search space = 2^n
marked_index = 6      # the basis state marked
overshoot = 2         # extra iterations to show overshoot

# helpers

def uniform_state(N):
    """Uniform superposition over N basis states."""
    return np.ones(N, dtype=np.complex128) / np.sqrt(N)

def oracle_matrix(N, marked):
    """Oracle: flip phase of marked state."""
    O = np.eye(N, dtype=np.complex128)
    O[marked, marked] = -1.0
    return O

def diffusion_matrix(N):
    """Diffusion operator: 2|s><s| - I."""
    s = uniform_state(N).reshape(-1, 1)
    return 2 * (s @ s.conj().T) - np.eye(N, dtype=np.complex128)

def grover_simulation(n_qubits, marked, extra=0):
    """Run Grover iterations and return probability history."""
    N = 2 ** n_qubits
    if not (0 <= marked < N):
        raise ValueError(f"marked_index must be between 0 and {N-1}")
    
    O = oracle_matrix(N, marked)
    D = diffusion_matrix(N)
    optimal_k = int(np.floor(np.pi / 4 * np.sqrt(N)))

    state = uniform_state(N)

    probs_per_iter = [np.abs(state) ** 2]
    marked_probs = [probs_per_iter[-1][marked].real]

    total_iters = optimal_k + extra
    for _ in range(total_iters):
        state = D @ (O @ state)
        probs = np.abs(state) ** 2
        probs_per_iter.append(probs)
        marked_probs.append(probs[marked].real)
    
    return probs_per_iter, marked_probs, optimal_k

# run grover
N = 2 ** n_qubits
probs_per_iter, marked_probs, optimal_k = grover_simulation(n_qubits, marked_index, overshoot)
num_frames = len(probs_per_iter)

# animation: bar chart of probabilities

fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(N)
bars = ax.bar(x, probs_per_iter[0])
ax.set_ylim(0, max(0.25, max([p.max() for p in probs_per_iter]) * 1.1))
ax.set_xlabel("Basis state |x⟩ (decimal)")
ax.set_ylabel("Probability")

# highlight marked bar

for i, rect in enumerate(bars):
    if i == marked_index:
        rect.set_hatch("//")

def update(frame):
    for rect, h in zip(bars, probs_per_iter[frame]):
        rect.set_height(float(h))
    ax.set_title(
        f"Grover’s Algorithm (n={n_qubits}, marked={marked_index})\n"
        f"Iteration {frame}/{num_frames-1} | P(marked)={marked_probs[frame]:.3f}"
    )
    return bars

anim = FuncAnimation(fig, update, frames=num_frames, interval=800, blit=False)

# save animation
anim.save("grover_probability.gif", writer=PillowWriter(fps=1))
plt.show()

# line chart: probability of marked state vs iteration

plt.figure(figsize=(7,4))
plt.plot(range(num_frames), marked_probs, marker="o")
plt.xlabel("Iteration")
plt.ylabel("P(marked)")
plt.title(f"Grover Amplification (optimal ≈ {optimal_k})")
plt.grid(True)
plt.savefig("grover_marked_probability.png", dpi=150)
plt.show()
