import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import contextily as ctx
from pyproj import Transformer
from matplotlib_scalebar.scalebar import ScaleBar
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

# ==========================================
# 1. CONFIGURAÇÕES GERAIS
# ==========================================
local_name = "Kansas_2"  # Nome do local para salvar o arquivo
lat_tower = 38.031141       # Latitude Real
lon_tower = -97.469187      # Longitude Real
domain_width = 2000    # Largura total da área de DADOS (m)
domain_height = 2000   # Altura total da área de DADOS (m)
padding_factor = 0.05  # 5% de "respiro" além do zoom definido

# ZOOM:
# 0.5 = Zoom IN (Foca no centro)
# 1.0 = Tamanho original
# 1.5 = Zoom OUT
plot_zoom_factor = 0.5

# Configurações Visuais
north_arrow_path = 'assets/north_arrow.png' 
north_arrow_zoom = 0.015 
north_arrow_offset_x = 0.04 
north_arrow_offset_y = 0.96 
bbox_alpha_elements = 0.5 

# ==========================================
# 2. FUNÇÃO AUXILIAR (Cálculo Inteligente de Tiques)
# ==========================================
def get_smart_tick_interval(view_range_m):
    """
    Calcula um intervalo de tiques (múltiplo de 50) adequado para o zoom atual.
    Tenta manter entre 4 e 8 tiques visíveis em cada eixo.
    """
    # Lista de intervalos aceitáveis (Múltiplos de 50)
    allowed_steps = [50, 100, 150, 200, 250, 500, 1000, 2000]
    
    # Estimativa bruta: queremos dividir a visão em ~5 partes
    raw_step = view_range_m / 5
    
    # Acha o valor na lista mais próximo da estimativa
    best_step = min(allowed_steps, key=lambda x: abs(x - raw_step))
    return best_step

# ==========================================
# 3. PROCESSAMENTO DE DADOS
# ==========================================
try:
    ffp_data = pd.read_csv('results/footprint_climatology.csv', header=None).values
except FileNotFoundError:
    # Dados fictícios para teste caso o arquivo não exista
    print("Aviso: CSV não encontrado. Gerando dados fictícios.")
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x, y)
    ffp_data = np.exp(-(X**2 + Y**2))

to_mercator = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
tower_x, tower_y = to_mercator.transform(lon_tower, lat_tower)

rows, cols = ffp_data.shape
x_rel = np.linspace(-domain_width/2, domain_width/2, cols)
y_rel = np.linspace(-domain_height/2, domain_height/2, rows)
X, Y = np.meshgrid(x_rel + tower_x, y_rel + tower_y)

flat_data = ffp_data.flatten()
sorted_indices = np.argsort(flat_data)[::-1]
cumulative_data = np.cumsum(flat_data[sorted_indices])
normalized_cum = cumulative_data / cumulative_data[-1]
cum_matrix_flat = np.zeros_like(normalized_cum)
cum_matrix_flat[sorted_indices] = normalized_cum
cum_matrix = cum_matrix_flat.reshape(ffp_data.shape)
plot_data = 1 - cum_matrix

# ==========================================
# 4. PLOTAGEM
# ==========================================
fig, ax = plt.subplots(figsize=(11, 10))

# Contornos
levels = np.arange(0.1, 1.0, 0.1) 
cf = ax.contourf(X, Y, plot_data, levels=levels, cmap='inferno', alpha=0.7)
ax.contour(X, Y, plot_data, levels=levels, colors='white', linewidths=0.5, alpha=0.4)
ax.scatter(tower_x, tower_y, marker='.', s=80, c='black', edgecolors='black', linewidth=1, zorder=100, label='Torre')

# ---------------------------------------------------------
# LÓGICA DE ZOOM E PADDING INTELIGENTE
# ---------------------------------------------------------

# 1. Calcula o tamanho da visão baseada no zoom
current_view_w = domain_width * plot_zoom_factor
current_view_h = domain_height * plot_zoom_factor

# 2. Calcula o intervalo de tiques baseado nesse zoom (Multiplos de 50)
dynamic_interval = get_smart_tick_interval(current_view_w)

# 3. Define limites COM PADDING
# O padding é adicionado SOBRE o tamanho do zoom para garantir borda livre
half_w_padded = (current_view_w / 2) * (1 + padding_factor)
half_h_padded = (current_view_h / 2) * (1 + padding_factor)

xlim_min = tower_x - half_w_padded
xlim_max = tower_x + half_w_padded
ylim_min = tower_y - half_h_padded
ylim_max = tower_y + half_h_padded

ax.set_xlim(xlim_min, xlim_max)
ax.set_ylim(ylim_min, ylim_max)

# 4. Correção de Aspect Ratio (Importante para não distorcer o quadrado)
ax.set_aspect('equal', adjustable='box')

# 5. Geração dos Tiques Simétricos
# Usamos np.ceil para garantir que os tiques cubram até a borda do padding
n_ticks_x = int(np.ceil(half_w_padded / dynamic_interval))
n_ticks_y = int(np.ceil(half_h_padded / dynamic_interval))

xticks_rel = np.arange(-n_ticks_x * dynamic_interval, (n_ticks_x * dynamic_interval) + 1, dynamic_interval)
yticks_rel = np.arange(-n_ticks_y * dynamic_interval, (n_ticks_y * dynamic_interval) + 1, dynamic_interval)

ax.set_xticks(xticks_rel + tower_x)
ax.set_yticks(yticks_rel + tower_y)
ax.set_xticklabels([f"{int(val)}" for val in xticks_rel], fontsize=10)
ax.set_yticklabels([f"{int(val)}" for val in yticks_rel], fontsize=10, rotation=90, va='center')

# Mapa de Fundo
try:
    ctx.add_basemap(ax, source=ctx.providers.Esri.WorldImagery, attribution=False, reset_extent=False)
except:
    print("Aviso: Erro no mapa.")

# Textos
ax.set_xlabel("East-West Distance (m)", fontsize=12)
ax.set_ylabel("North-South Distance (m)", fontsize=12)
#ax.set_title(f"Flux Tower Footprint (Local: {local_name})", fontsize=14, pad=15)
ax.grid(True, color='white', linestyle='--', linewidth=0.6, alpha=0.4)

# ==========================================
# 5. COMPONENTES FINAIS
# ==========================================
cbar = plt.colorbar(cf, ax=ax, shrink=0.8, pad=0.03)
cbar.set_ticks(np.arange(0.1, 1.0, 0.1))
cbar.set_ticklabels(['90%', '80%', '70%', '60%', '50%', '40%', '30%', '20%', '10%'])
cbar.set_label('Cumulative Flux Contribution (%)', rotation=270, labelpad=20, fontsize=11)

# Seta Norte
try:
    img = mpimg.imread(north_arrow_path)
    imagebox = OffsetImage(img, zoom=north_arrow_zoom)
    ab = AnnotationBbox(imagebox, (north_arrow_offset_x, north_arrow_offset_y),
                        xycoords='axes fraction', box_alignment=(0.5, 0.5), frameon=True, 
                        bboxprops=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=bbox_alpha_elements)) 
    ax.add_artist(ab)
except FileNotFoundError:
    pass # Fallback omitido para brevidade

legend_elements = [
    plt.Line2D([0], [0], marker='.', color='black', label=f'EC Tower ({local_name})\nlat:{lat_tower}\nlon:{lon_tower}', markerfacecolor='black', markeredgecolor='black', markersize=15, linestyle='None'),
    mpatches.Patch(facecolor='none', edgecolor='white', label='Contour Lines')
]
ax.legend(handles=legend_elements, loc='upper right', framealpha=bbox_alpha_elements, facecolor='white')

# BARRA DE ESCALA AUTOMÁTICA
# Removemos 'fixed_value'. O 'length_fraction=0.2' garante que a barra tenha 
# cerca de 20% da largura do plot, ajustando o valor (ex: 100m, 200m, 500m) automaticamente.
ax.add_artist(ScaleBar(1, "m", length_fraction=0.25, location='lower right', box_alpha=bbox_alpha_elements))

plt.tight_layout()
plt.show()
fig.savefig(f"results/footprint_final_{local_name}.png", dpi=300)