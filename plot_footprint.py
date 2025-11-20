import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import contextily as ctx
from pyproj import Transformer
from matplotlib_scalebar.scalebar import ScaleBar
import matplotlib.patches as mpatches
import matplotlib.image as mpimg  # Importar para carregar imagens
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

# ==========================================
# 1. CONFIGURAÇÕES GERAIS
# ==========================================
lat_tower = -30.446637       # Latitude Real da Torre
lon_tower = -53.194489      # Longitude Real da Torre
domain_width = 2000    # Largura total da área simulada (m)
domain_height = 2000   # Altura total da área simulada (m)
tick_interval = 500    # Intervalo dos números nos eixos (m)
padding_factor = 0.01  # 5% de margem extra nas bordas (o "respiro")

north_arrow_path = 'assets/north_arrow.png' 
north_arrow_zoom = 0.015 # Ajuste este valor para mudar o tamanho da seta (0.1 = 10% do tamanho original da imagem)
north_arrow_offset_x = 0.04 # Posição horizontal (0 = esq, 1 = dir)
north_arrow_offset_y = 0.96 # Posição vertical (0 = baixo, 1 = cima)
bbox_alpha_elements = 0.5 # Transparência do fundo da seta (0 = transparente, 1 = opaco)
# ==========================================
# 2. PROCESSAMENTO
# ==========================================
ffp_data = pd.read_csv('results/footprint_climatology.csv', header=None).values

# Transformação de coordenadas (GPS -> Metros Web Mercator)
to_mercator = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
tower_x, tower_y = to_mercator.transform(lon_tower, lat_tower)

# Criar Grid
rows, cols = ffp_data.shape
x_rel = np.linspace(-domain_width/2, domain_width/2, cols) # Eixo relativo
y_rel = np.linspace(-domain_height/2, domain_height/2, rows)
X, Y = np.meshgrid(x_rel + tower_x, y_rel + tower_y) # Eixo absoluto para plotagem

# Cálculo do Acumulado
flat_data = ffp_data.flatten()
sorted_indices = np.argsort(flat_data)[::-1] # Do maior para o menor
sorted_data = flat_data[sorted_indices]
cumulative_data = np.cumsum(sorted_data)
normalized_cum = cumulative_data / cumulative_data[-1]

# Reconstrução da matriz
cum_matrix_flat = np.zeros_like(normalized_cum)
cum_matrix_flat[sorted_indices] = normalized_cum
cum_matrix = cum_matrix_flat.reshape(ffp_data.shape)

# Inversão para plotagem (Pico = 1.0, Borda = 0.0)
plot_data = 1 - cum_matrix

# ==========================================
# 3. PLOTAGEM
# ==========================================
fig, ax = plt.subplots(figsize=(11, 10))

# A. Contornos Preenchidos (Heatmap)
# Definimos níveis de 0.1 a 0.9
levels = np.arange(0.1, 1.0, 0.1) 
# cmap 'jet' ou 'nipy_spectral' costumam separar bem as faixas percentuais, 
# mas 'inferno' ou 'plasma' são mais modernos e perceptíveis para daltônicos.
cf = ax.contourf(X, Y, plot_data, levels=levels, cmap='inferno', alpha=0.7)

# B. Linhas de Contorno (para definição exata)
# Desenhamos linhas brancas em todos os níveis de 10%
ax.contour(X, Y, plot_data, levels=levels, colors='white', linewidths=0.5, alpha=0.4)

# C. Torre
ax.scatter(tower_x, tower_y, marker='.', s=80, c='black', edgecolors='black', linewidth=1, zorder=100, label='Torre')

# D. Mapa de Satélite
try:
    ctx.add_basemap(ax, source=ctx.providers.Esri.WorldImagery, attribution=False)
except:
    print("Aviso: Não foi possível baixar o mapa de satélite.")

# ==========================================
# 4. EIXOS SIMÉTRICOS (0 no Centro)
# ==========================================
# Define os tiques relativos (ex: -1000, -500, 0, 500...)
xticks_rel = np.arange(-domain_width/2, (domain_width/2) + 1, tick_interval)
yticks_rel = np.arange(-domain_height/2, (domain_height/2) + 1, tick_interval)

# Aplica nas coordenadas reais
ax.set_xticks(xticks_rel + tower_x)
ax.set_yticks(yticks_rel + tower_y)

# Substitui o texto pelos valores relativos
ax.set_xticklabels([f"{int(val)}" for val in xticks_rel], fontsize=10, rotation=0, ha='center')
ax.set_yticklabels([f"{int(val)}" for val in yticks_rel], fontsize=10, rotation=90, va='center')

# Calculamos o tamanho da margem em metros
pad_x = domain_width * padding_factor
pad_y = domain_height * padding_factor

# Definimos os limites da visualização (Grid + Margem)
limit_x_min = tower_x - domain_width/2 - pad_x
limit_x_max = tower_x + domain_width/2 + pad_x
limit_y_min = tower_y - domain_height/2 - pad_y
limit_y_max = tower_y + domain_height/2 + pad_y

ax.set_xlim(limit_x_min, limit_x_max)
ax.set_ylim(limit_y_min, limit_y_max)

ax.set_xlabel("East-West Distance (m)", fontsize=12)
ax.set_ylabel("North-South Distance (m)", fontsize=12)
ax.set_title("Flux Footprint (Kljun et al., 2015)", fontsize=14, pad=15)
ax.grid(True, color='white', linestyle='--', linewidth=0.6, alpha=0.4)

# ==========================================
# 5. BARRA DE CORES PERSONALIZADA (PERCENTUAIS)
# ==========================================
# Criar a barra
cbar = plt.colorbar(cf, ax=ax, shrink=0.8, pad=0.03)

# Definir onde ficam os tiques da barra (0.1, 0.2 ... 0.9)
ticks_loc = np.arange(0.1, 1.0, 0.1)
cbar.set_ticks(ticks_loc)

# O TRUQUE: O valor plotado 0.9 corresponde à área que acumula os PRIMEIROS 10% do fluxo.
# O valor plotado 0.1 corresponde à área que acumula 90% do fluxo.
# Então invertemos a lista de labels:
cbar.set_ticklabels(['90%', '80%', '70%', '60%', '50%', '40%', '30%', '20%', '10%'])

# Título da Barra
cbar.set_label('Cumulative Flux Contribution (%)', rotation=270, labelpad=20, fontsize=11)

# B. Seta de Norte (IMAGEM PNG COM FUNDO TRANSLÚCIDO)
try:
    img = mpimg.imread(north_arrow_path)
    imagebox = OffsetImage(img, zoom=north_arrow_zoom)
    
    # NOVO: Adicionamos o bbox para o fundo branco translúcido
    ab = AnnotationBbox(imagebox, (north_arrow_offset_x, north_arrow_offset_y),
                        xycoords='axes fraction',
                        box_alignment=(0.5, 0.5), 
                        frameon=True, # Permitir que o frame seja desenhado
                        bboxprops=dict(boxstyle="square,pad=0.2", # Estilo da caixa
                                       fc="white", # Face color (fundo) branco
                                       ec="none",  # Edge color (borda) nenhuma
                                       alpha=bbox_alpha_elements)) # Transparência
    ax.add_artist(ab)
except FileNotFoundError:
    print(f"AVISO: Imagem '{north_arrow_path}' não encontrada. Usando seta padrão.")
    # Fallback para seta padrão
    ax.annotate('N', xy=(0.05, 0.95), xytext=(0.05, 0.87),
                arrowprops=dict(facecolor='white', edgecolor='black', width=5, headwidth=15),
                ha='center', va='center', fontsize=14, fontweight='bold', color='white',
                xycoords='axes fraction', textcoords='axes fraction',
                bbox=dict(boxstyle="square,pad=0.1", fc="black", ec="none", alpha=0.3))

# ==========================================
# 6. ACABAMENTOS FINAIS
# ==========================================
# Legenda Manual
legend_elements = [
    plt.Line2D([0], [0], marker='.', color='black', label='EC Tower',
               markerfacecolor='black', markeredgecolor='black', markersize=15, linestyle='None'),
    mpatches.Patch(facecolor='none', edgecolor='white', label='Contour Lines (10% to 90%)')
]
ax.legend(handles=legend_elements, loc='upper right', framealpha=bbox_alpha_elements, facecolor='white')

# ScaleBar
ax.add_artist(ScaleBar(1, "m", length_fraction=0.2, location='lower right', box_alpha=bbox_alpha_elements))

plt.tight_layout()
plt.show()
fig.savefig("results/footprint_final.png", dpi=300)