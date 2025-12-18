import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# Definição do sistema de EDOs
def modelo(y, t):
    P, B, H, N = y
    
    # Parâmetros dados no exercício
    b0 = 5.0
    m = 1.0
    gamma = 1.0
    delta = 1.0
    c = 1.0
    k = 1.0
    
    # Termo de recrutamento real (M(B,P))
    # M = max(B - k*B*P, 0)
    recrutamento = max(B - k*B*P, 0.0)
    
    # EDOs
    dP_dt = -delta * P + c * B * P
    dB_dt = -(m + gamma) * B + b0 * H
    dH_dt = recrutamento - (m + gamma) * H
    dN_dt = recrutamento - m * N
    
    return [dP_dt, dB_dt, dH_dt, dN_dt]

# Condições iniciais
P0 = 1.0  # População inicial de predadores
B0 = 1.0  # Potencial de nascimentos inicial
H0 = 1.0  # Variável auxiliar inicial
N0 = 1.0  # População inicial de presas

y0 = [P0, B0, H0, N0]

# Vetor de tempo
t = np.linspace(0, 125, 1000)

# Resolução numérica
solucao = odeint(modelo, y0, t)
P = solucao[:, 0]
B = solucao[:, 1]
H = solucao[:, 2]
N = solucao[:, 3]

# 4. Plotagem com EIXOS DUPLOS
fig, ax1 = plt.subplots(figsize=(10, 6))

# Eixo da Esquerda (Presas)
color = 'tab:blue'
ax1.set_xlabel('Tempo (t)')
ax1.set_ylabel('População de Presas (N)', color=color)
ax1.plot(t, N, color=color, linewidth=2, label='Presas (N)')
ax1.tick_params(axis='y', labelcolor=color)
ax1.set_ylim(0, max(N)*1.1) # Ajusta escala para presas

# Eixo da Direita (Predadores)
ax2 = ax1.twinx()  # Cria um segundo eixo Y compartilhando o mesmo eixo X
color = 'tab:red'
ax2.set_ylabel('População de Predadores (P)', color=color)
ax2.plot(t, P, color=color, linewidth=2, linestyle='--', label='Predadores (P)')
ax2.tick_params(axis='y', labelcolor=color)
ax2.set_ylim(0, max(P)*1.1) # Ajusta escala para predadores

# Título e Grade
plt.title('Dinâmica Populacional')
ax1.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

# 5. Gráfico de Fase (Para confirmar a convergência)
plt.figure(figsize=(6, 6))
plt.plot(N, P, color='purple')
plt.plot(N[0], P[0], 'go', label='Início')
plt.plot(N[-1], P[-1], 'ro', label='Fim (Equilíbrio)')
plt.xlabel('Presas (N)')
plt.ylabel('Predadores (P)')
plt.title('Plano de Fase: Ciclo Limite Amortecido')
plt.legend()
plt.grid(True)
plt.show()

# Análise de controle de pragas
media_presa = np.mean(N[int(len(t)/2):]) # Média na segunda metade do tempo
print(f"População média de presas no estado estacionário/oscilatório: {media_presa:.2f}")