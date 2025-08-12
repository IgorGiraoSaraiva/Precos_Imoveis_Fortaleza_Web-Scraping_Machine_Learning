import streamlit as st
import joblib
import pandas as pd
from geopy.geocoders import OpenCage
from geopy.distance import geodesic
import os 
import time 

# Configuração base
st.set_page_config(page_title="Previsor de Imóveis - Fortaleza", layout="wide")
MINHA_API_KEY = "Inserir API"

# Pontos de Interesse em Fortaleza (Latitude, Longitude)
PONTOS_INTERESSE = {
    'beira_mar': (-3.722, -38.493),
    'iguatemi': (-3.754, -38.490),
    'parque_coco': (-3.752, -38.495),
    'centro_fashion': (-3.717, -38.530),
    'campus_pici': (-3.745, -38.574)  
}
MAE_MODELO = 162265.03
#Funções de Apoio
@st.cache_resource
def carregar_recursos():
    modelo = joblib.load('joblib/modelo_xgb.joblib') if os.path.exists('joblib/modelo_xgb.joblib') else None
    colunas = joblib.load('joblib/model_columns.joblib') if os.path.exists('joblib/model_columns.joblib') else None
    return modelo, colunas

@st.cache_data
def buscar_dados_geograficos(endereco_query, api_key):
    try:
        geolocator = OpenCage(api_key=api_key, user_agent="app_previsao_imoveis_fortaleza")
        location = geolocator.geocode(endereco_query, timeout=30)
        time.sleep(1) 
        if location and location.raw:
            lat, lon = location.latitude, location.longitude
            components = location.raw.get('components', {})
            bairro = components.get('suburb', components.get('city_district', 'Desconhecido'))
            return location, lat, lon, bairro
        else:
            return None, None, None, None
    except Exception as e:
        return f"ERRO_API: {e}", None, None, None

#Interface do usuário
# Carrega os arquivos
modelo, colunas_modelo = carregar_recursos()

# Título da Aplicação
st.title('🤖 Previsor de Valor de Imóveis em Fortaleza')

# Barra Lateral de Inputs
st.sidebar.header('Insira as Características do Imóvel')
endereco = st.sidebar.text_input(label='Endereço ou CEP do Imóvel:', placeholder='Ex: Av. Beira Mar, 1234')
tamanho = st.sidebar.number_input(label='Área (m²)', min_value=20, max_value=1000, value=90, step=5)
quartos = st.sidebar.slider(label='Quantidade de Quartos', min_value=1, max_value=6, value=3)
banheiros = st.sidebar.slider(label='Quantidade de Banheiros', min_value=1, max_value=6, value=2)
vagas = st.sidebar.slider(label='Vagas de Garagem', min_value=0, max_value=5, value=2)
st.sidebar.divider()
calcular = st.sidebar.button('Estimar Valor', type="primary", use_container_width=True)


#Pipeline para lógica de calculo
if calcular:
    # Validações iniciais
    if not endereco:
        st.warning("⚠️ Por favor, insira um endereço para iniciar a estimativa.")
    elif modelo is None or colunas_modelo is None:
        st.error("ERRO: Arquivos do modelo ou de colunas não encontrados. Verifique a pasta do projeto.")
    else:
        with st.spinner("Buscando e validando o endereço... Isso pode levar um momento."):
            query = f"{endereco}, Fortaleza, Ceará, Brazil"
            location, lat, lon, bairro = buscar_dados_geograficos(query, MINHA_API_KEY)

            if isinstance(location, str) and location.startswith("ERRO_API"):
                st.error(f"Ocorreu um erro ao contatar a API de geocodificação: {location}")
            elif location is None:
                st.error("❌ Endereço não encontrado. Tente ser mais específico ou usar um CEP.")
            else:
                # --- NOVO LAYOUT DE RESULTADOS ---
                st.header(f"Análise para: *{location.address}*", divider='rainbow')
                
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.subheader("📍 Localização no Mapa")
                    map_data = pd.DataFrame({'latitude': [lat], 'longitude': [lon]})
                    st.map(map_data, zoom=15)

                with col2:
                    st.subheader("💰 Estimativa Financeira")
                    
                    distancias = {f'dist_{nome}_km': geodesic((lat, lon), coord).kilometers for nome, coord in PONTOS_INTERESSE.items()}
                    input_data = {
                        'tamanho (m²)': tamanho, 'qtd_quartos': quartos, 'qtd_banheiro': banheiros,
                        'qtd_vagas': vagas, 'Bairro': bairro, **distancias
                    }
                    input_df = pd.DataFrame([input_data])
                    input_df_encoded = pd.get_dummies(input_df, columns=['Bairro'])
                    input_final = input_df_encoded.reindex(columns=colunas_modelo, fill_value=0)
                    previsao = modelo.predict(input_final)[0]
                    valor_min = previsao - MAE_MODELO
                    valor_max = previsao + MAE_MODELO

                    st.metric(label="Valor de Venda Estimado", value=f"R$ {previsao:,.2f}")
                    st.divider()
                    
                    sub_col1, sub_col2 = st.columns(2)
                    with sub_col1:
                        st.metric(label="Faixa Mínima", value=f"R$ {valor_min:,.2f}")
                    with sub_col2:
                        st.metric(label="Faixa Máxima", value=f"R$ {valor_max:,.2f}")

                with st.expander("Ver resumo dos dados informados"):
                    st.markdown(f"""
                        - **Área:** `{tamanho}` m²
                        - **Quartos:** `{quartos}`
                        - **Banheiros:** `{banheiros}`
                        - **Vagas:** `{vagas}`
                        - **Bairro Identificado:** `{bairro}`
                    """)
else:
    st.info('Preencha os dados na barra lateral para iniciar a estimativa.')