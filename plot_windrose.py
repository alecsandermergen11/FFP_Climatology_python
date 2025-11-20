from windrose import WindroseAxes
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
import numpy as np

# ==========================================
# 1. PREPARAR DADOS
# ==========================================
# Se você já tem o 'df_footprint' do passo anterior, use ele direto.
df_footprint = pd.read_csv('data/input_footprint_kljun_ready_cs130.csv')
# Se não, descomente as linhas abaixo para testar com dados falsos:
# ws = np.random.weibull(2, 5000) * 3  # Velocidade simulada
# wd = np.random.normal(90, 40, 5000)  # Direção simulada (predominante Leste)
# wd = wd % 360 # Garantir 0-360

# Usando seus dados reais:
try:
    # Certifique-se de remover NaNs, senão o windrose dá erro
    clean_data = df_footprint.dropna(subset=['u_mean', 'wind_dir'])
    ws = clean_data['u_mean'].values
    wd = clean_data['wind_dir'].values
except NameError:
    print("DataFrame 'df_footprint' não encontrado. Rode o script de organização primeiro.")
    # Cria dados fictícios para não quebrar o exemplo
    ws = np.random.random(100) * 5
    wd = np.random.random(100) * 360

# ==========================================
# 2. PLOTAGEM DA ROSA DOS VENTOS
# ==========================================

# Criar a figura e o eixo polar especial do Windrose
fig = plt.figure(figsize=(8, 8))
rect = [0.1, 0.1, 0.8, 0.8] # Margens
ax = WindroseAxes(fig, rect)
fig.add_axes(ax)

# Plotar as barras (Bar Chart)
# normed=True: Mostra a frequência em Porcentagem (%)
# opening=0.8: Espaço entre as barras (estética)
# edgecolor='white': Linha branca para separar os blocos
ax.bar(wd, ws, 
       normed=True, 
       opening=0.8, 
       edgecolor='white', 
       cmap=cm.inferno, # Mesma paleta do seu footprint para consistência
       bins=np.arange(0, 10, 2)) # Faixas de velocidade: 0-2, 2-4, 4-6...

# ==========================================
# 3. PERSONALIZAÇÃO
# ==========================================
ax.set_title("Wind Climatology (Density & Speed)", fontsize=14, y=1.05)

# Ajustar a Legenda
# units='m/s': Unidade que aparece na legenda
ax.set_legend(title="Wind Speed (m/s)", 
              loc="lower right", 
              decimal_places=1,
              bbox_to_anchor=(1.1, -0.1))

plt.show()
fig.savefig("results/windrose_climatology.png", dpi=300)