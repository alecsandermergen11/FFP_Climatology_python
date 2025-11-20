import pandas as pd
import numpy as np

# ==============================================================================
# 1. CONFIGURAÇÕES DO USUÁRIO (EDITE AQUI)
# ==============================================================================

# A. Defina o período de interesse (1 ano de dados, por exemplo)
START_DATE = '2024-01-01 00:00:00'
END_DATE   = '2024-12-31 23:30:00'

# B. Parâmetros da Torre (Constantes físicas)
# zm = Altura da medição (acima do solo)
# d  = Deslocamento do plano zero (Zero plane displacement). Geralmente 0.67 * altura_dossel
# z0 = Comprimento de rugosidade (opcional, se não tiver nos dados time-series)
# h  = Altura da Camada Limite Planetária (PBL). Se não tiver medido, usaremos um valor fixo ou estimado.
CONSTANTS = {
    'zm': 3.0,   # Ex: Torre de 30 metros
    'd': 0.5,    # Ex: Floresta alta (0.67 * 30m = 20m)
    'h_default': 2000.0 # Valor padrão para PBL se não houver dados
}

# C. Mapeamento de Colunas (Dicionário de tradução)
# Chave (Esquerda): Nome padrão que o script VAI CRIAR.
# Valor (Direita): Nome da coluna NO SEU ARQUIVO ORIGINAL.
# Deixe como None se você quiser usar um valor constante ou se a coluna não existe.
COL_MAPPING = {
    'timestamp': 'timestamp',    # Coluna de data/hora
    'u_mean':    'u_rot',       # Velocidade média do vento (m/s)
    'u_star':    'u*',      # Velocidade de fricção (m/s)
    'ol':        'L',        # Comprimento de Obukhov (m)
    'sigma_v':   'v_var',        # Desvio padrão da velocidade lateral (m/s). ATENÇÃO: Às vezes vem como variância (v_var), precisa tirar raiz quadrada.
    'wind_dir':  'wind_dir',       # Direção do vento (graus)
    'z0':        None            # Se None, o script vai tentar calcular ou ignorar
}

# OBS: O modelo Kljun precisa de sigma_v (desvio padrão). 
# Se você tem variância de v (v'v'), precisaremos calcular a raiz quadrada no passo 4.

# ==============================================================================
# 2. CARREGAMENTO DOS DADOS
# ==============================================================================

# Exemplo: Carregando dois arquivos CSV (Ano 1 e Ano 2)
# Substitua pelos seus caminhos reais
try:
    # Supondo que você tenha carregado seus dados assim:
    df1 = pd.read_csv(r"C:\Users\mergen_southalabama\Documents\CS_130.csv", na_values=['-999', 'NaN'])
    # df2 = pd.read_csv('dados_brutos_2024.csv', na_values=['-9999', 'NaN'])

    print("DataFrames carregados.")

except Exception as e:
    print(f"Erro ao carregar dados: {e}")

# ==============================================================================
# 3. FUNÇÃO DE ORGANIZAÇÃO (O "MOTOR" DO SCRIPT)
# ==============================================================================

def prepare_kljun_data(dfs, mapping, start, end, consts):
    """
    Função que unifica, filtra e renomeia os dados para o padrão FFP.
    """
    print("--- Iniciando Processamento ---")
    
    # 1. Concatenar DataFrames
    full_df = pd.concat(dfs, ignore_index=True)
    print(f"Total de linhas brutas: {len(full_df)}")
    
    # 2. Converter Timestamp
    col_time = mapping['timestamp']
    full_df[col_time] = pd.to_datetime(full_df[col_time])
    
    # 3. Filtrar pelo Período
    mask = (full_df[col_time] >= start) & (full_df[col_time] <= end)
    ffp_input = full_df.loc[mask].copy()
    ffp_input = ffp_input.sort_values(by=col_time).reset_index(drop=True)
    print(f"Linhas dentro do período ({start} a {end}): {len(ffp_input)}")
    
    # 4. Renomear e Selecionar Colunas
    # Criamos um DataFrame novo só com o que interessa
    final_df = pd.DataFrame()
    final_df['timestamp'] = ffp_input[col_time]
    
    # Loop para mapear colunas básicas
    for target_col, source_col in mapping.items():
        if target_col == 'timestamp': continue
        
        if source_col is not None and source_col in ffp_input.columns:
            final_df[target_col] = ffp_input[source_col]
        else:
            print(f"Aviso: Coluna '{target_col}' não encontrada ou definida como None.")
            final_df[target_col] = np.nan # Placeholder
            
    # 5. Processamentos Específicos (Física)
    
    # A. Ajuste do sigma_v (Se o dado original for variância v'v', tirar raiz)
    # Verifique se seus dados são Desvio Padrão (m/s) ou Variância (m2/s2)
    # Se for variância, descomente a linha abaixo:
    # final_df['sigma_v'] = np.sqrt(final_df['sigma_v']) 
    
    # B. Zm (Altura de medição aerodinâmica)
    # O modelo pede zm acima do plano de deslocamento (zm - d)
    # Ou pede zm geométrico e você passa d separado. 
    # Geralmente, preparamos o Z_minus_d (z_m - d)
    final_df['zm'] = consts['zm'] - consts['d']
    
    # C. Altura da Camada Limite (Boundary Layer Height - h)
    # Se não tiver dados de h, usamos a constante padrão
    if 'h' not in final_df.columns or final_df['h'].isnull().all():
        final_df['h'] = consts['h_default']
        
    # 6. Limpeza de Qualidade (QC)
    # Remover linhas onde u_star é muito baixo (turbulência insuficiente)
    # ou onde wind_dir é NaN
    original_len = len(final_df)
    final_df = final_df.dropna(subset=['u_mean', 'u_star', 'ol', 'sigma_v', 'wind_dir'])
    
    # Remover u_star negativo (erro físico) ou zero
    final_df = final_df[final_df['u_star'] > 0.01]
    
    print(f"Linhas removidas por QC (NaNs ou dados ruins): {original_len - len(final_df)}")
    print(f"Dados finais prontos: {len(final_df)} linhas.")
    
    return final_df

def wind_vector_mean(df):

    if len(df) == 0:
        return pd.Series({"u_mean_mean": np.nan,
                          "wind_dir_mean": np.nan})

    speed = df["u_mean"].values
    direction = df["wind_dir"].values

    theta = np.radians(direction)

    u = -speed * np.sin(theta)
    v = -speed * np.cos(theta)

    u_mean = u.mean()
    v_mean = v.mean()

    speed_mean = np.sqrt(u_mean**2 + v_mean**2)
    dir_mean = np.degrees(np.arctan2(-u_mean, -v_mean)) % 360

    return pd.Series({
        "u_mean_mean": speed_mean,
        "wind_dir_mean": dir_mean
    })
# ==============================================================================
# 4. EXECUTAR
# ==============================================================================

# Lista dos dataframes a serem unidos
lista_de_frames = [df1]

# Rodar a função
df_footprint = prepare_kljun_data(
    dfs=lista_de_frames,
    mapping=COL_MAPPING,
    start=START_DATE,
    end=END_DATE,
    consts=CONSTANTS
)

# ==============================================================================
# 5. VISUALIZAÇÃO E EXPORTAÇÃO
# ==============================================================================

print("\n--- Amostra dos Dados Prontos ---")
print(df_footprint.head())

df_footprint = df_footprint.set_index("timestamp")

daily = df_footprint.resample("1h").apply(wind_vector_mean)
df_footprint = df_footprint.resample("1h").mean()

df_footprint['u_mean'] = daily["u_mean_mean"]
df_footprint['wind_dir'] = daily["wind_dir_mean"]

# Exportar para CSV limpo (opcional)
df_footprint.to_csv('data/input_footprint_kljun_ready_cs130.csv', index=False)

# --- COMO USAR ISSO NA FUNÇÃO DO KLJUN ---
# Agora você pode passar as colunas como vetores numpy para a sua função
# Exemplo (pseudo-código):
# FFP = FFP_climatology(
#     zm = df_footprint['z_minus_d'].values, 
#     umean = df_footprint['u_mean'].values, 
#     h = df_footprint['h'].values, 
#     ol = df_footprint['ol'].values, 
#     sigmav = df_footprint['sigma_v'].values, 
#     ustar = df_footprint['u_star'].values, 
#     wind_dir = df_footprint['wind_dir'].values
# )