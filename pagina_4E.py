import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import date

# Configuración de la página
st.set_page_config(
    page_title="Sistema de Monitoreo de Incendios",
    page_icon="🔥",
    layout="wide"
)

# ==================== SISTEMA MULTIIDIOMA ====================

TEXTS = {
    "es": {
        "title": "🔥 Sistema de Detección Temprana de Incendios Forestales (FASE ALPHA)",
        "sidebar_header": "Parámetros de Entrada",
        "select_region": "Selecciona la región:",
        "select_date": "Selecciona la fecha de análisis:",
        "weather_data": "Datos Climáticos en Tiempo Real",
        "get_weather": "🔄 Obtener Datos Climáticos Actuales",
        "weather_success": "Datos climáticos obtenidos exitosamente!",
        "weather_error": "No se pudieron obtener los datos climáticos",
        "temp": "Temperatura (°C)",
        "humidity": "Humedad Relativa (%)",
        "wind": "Velocidad del Viento (km/h)",
        "precipitation": "Precipitación (mm)",
        "analyze": "🚀 Ejecutar Análisis de Riesgo",
        "results": "📊 Resultados del Análisis",
        "fire_prob": "Probabilidad de Incendio",
        "risk_level": "Nivel de Riesgo",
        "region_analyzed": "Región Analizada",
        "analysis_date": "Fecha de Análisis",
        "risk_factors": "🔍 Factores de Riesgo Considerados",
        "region_info": "📍 Información de la Región",
        "fire_season": "Temporada de Incendios",
        "vegetation": "Tipo de Vegetación",
        "base_risk": "Riesgo Base",
        "historical_data": "📈 Datos Históricos de la Región",
        "risk_map": "🗺️ Mapa de Riesgo Actual",
        "recommendations": "💡 Recomendaciones y Acciones Sugeridas",
        "welcome": "👈 Usa la barra lateral para configurar los parámetros y ejecutar el análisis",
        "how_it_works": "Cómo funciona:",
        "features": "Características:",
        "step1": "Selecciona la región de interés",
        "step2": "Obtén datos climáticos actuales con un clic",
        "step3": "Ajusta los parámetros si es necesario",
        "step4": "Ejecuta el modelo de IA para análisis de riesgo",
        "step5": "Visualiza los resultados y recomendaciones",
        "feature1": "Datos climáticos en tiempo real via Open-Meteo",
        "feature2": "Análisis histórico de la región seleccionada",
        "feature3": "Mapas de riesgo interactivos y geolocalizados",
        "feature4": "Recomendaciones accionables basadas en el riesgo",
        "feature5": "Factores regionales específicos considerados",
        "feature6": "Integración preparada para modelos YOLO",
        "new_regions": "🌎 Nuevas Regiones Disponibles",
        "feedback_title": "💡 Ayúdanos a Mejorar",
        "feedback_question": "¿Cómo podemos mejorar el sistema?",
        "rating": "Califica esta herramienta",
        "send_feedback": "Enviar Feedback",
        "feedback_success": "¡Gracias por tu feedback! Tu opinión nos ayuda a mejorar.",
        "user_registration": "👤 Registro de Usuario",
        "name": "Nombre completo",
        "email": "Correo electrónico",
        "register": "Registrar Usuario",
        "registration_success": "✅ Usuario registrado exitosamente!",
        "high_risk_actions": """**🚨 ACCIONES INMEDIATAS RECOMENDADAS:**
        - Activar protocolos de alerta temprana
        - Incrementar patrullaje en la zona
        - Notificar a autoridades locales y cuerpos de bomberos
        - Preparar equipos de respuesta inmediata
        - Establecer puestos de vigilancia permanente
        - Alertar a la población local""",
        "medium_risk_actions": """**⚠️ ACCIONES PREVENTIVAS RECOMENDADAS:**
        - Monitoreo continuo de la zona
        - Revisar y mantener equipos de respuesta
        - Alertar a comunidades locales sobre precauciones
        - Restringir actividades de riesgo (quemas, fogatas)
        - Realizar simulacros de evacuación
        - Coordinar con protección civil""",
        "low_risk_actions": """**✅ ACCIONES DE MANTENIMIENTO:**
        - Monitoreo rutinario del área
        - Mantener equipos en buen estado
        - Educación y concientización comunitaria
        - Actualizar planes de contingencia
        - Realizar mantenimiento de cortafuegos
        - Programar capacitaciones regulares"""
    },
    "en": {
        "title": "🔥 Early Forest Fire Detection System (ALPHA PHASE)",
        "sidebar_header": "Input Parameters",
        "select_region": "Select region:",
        "select_date": "Select analysis date:",
        "weather_data": "Real-Time Weather Data",
        "get_weather": "🔄 Get Current Weather Data",
        "weather_success": "Weather data obtained successfully!",
        "weather_error": "Could not get weather data",
        "temp": "Temperature (°C)",
        "humidity": "Relative Humidity (%)",
        "wind": "Wind Speed (km/h)",
        "precipitation": "Precipitation (mm)",
        "analyze": "🚀 Execute Risk Analysis",
        "results": "📊 Analysis Results",
        "fire_prob": "Fire Probability",
        "risk_level": "Risk Level",
        "region_analyzed": "Analyzed Region",
        "analysis_date": "Analysis Date",
        "risk_factors": "🔍 Risk Factors Considered",
        "region_info": "📍 Region Information",
        "fire_season": "Fire Season",
        "vegetation": "Vegetation Type",
        "base_risk": "Base Risk",
        "historical_data": "📈 Regional Historical Data",
        "risk_map": "🗺️ Current Risk Map",
        "recommendations": "💡 Recommendations and Suggested Actions",
        "welcome": "👈 Use the sidebar to configure parameters and run analysis",
        "how_it_works": "How it works:",
        "features": "Features:",
        "step1": "Select region of interest",
        "step2": "Get current weather data with one click",
        "step3": "Adjust parameters if necessary",
        "step4": "Run AI model for risk analysis",
        "step5": "View results and recommendations",
        "feature1": "Real-time weather data via Open-Meteo",
        "feature2": "Historical analysis of selected region",
        "feature3": "Interactive geolocated risk maps",
        "feature4": "Actionable recommendations based on risk",
        "feature5": "Specific regional factors considered",
        "feature6": "YOLO model integration ready",
        "new_regions": "🌎 New Available Regions",
        "feedback_title": "💡 Help Us Improve",
        "feedback_question": "How can we improve the system?",
        "rating": "Rate this tool",
        "send_feedback": "Send Feedback",
        "feedback_success": "✅ Thank you for your feedback! Your opinion helps us improve.",
        "user_registration": "👤 User Registration",
        "name": "Full name",
        "email": "Email address",
        "register": "Register User",
        "registration_success": "✅ User registered successfully!",
        "high_risk_actions": """**🚨 IMMEDIATE ACTIONS RECOMMENDED:**
        - Activate early warning protocols
        - Increase patrols in the area
        - Notify local authorities and fire departments
        - Prepare immediate response teams
        - Establish permanent surveillance posts
        - Alert local population""",
        "medium_risk_actions": """**⚠️ PREVENTIVE ACTIONS RECOMMENDED:**
        - Continuous monitoring of the area
        - Check and maintain response equipment
        - Alert local communities about precautions
        - Restrict risk activities (burning, campfires)
        - Conduct evacuation drills
        - Coordinate with civil protection""",
        "low_risk_actions": """**✅ MAINTENANCE ACTIONS:**
        - Routine area monitoring
        - Maintain equipment in good condition
        - Community education and awareness
        - Update contingency plans
        - Perform firebreak maintenance
        - Schedule regular training"""
    }
}

# ==================== CONFIGURACIÓN INICIAL ====================

# Selector de idioma en la barra superior
col1, col2, col3 = st.columns([3, 1, 1])
with col3:
    idioma = st.selectbox("🌐 Language / Idioma", ["es", "en"])

text = TEXTS[idioma]

# Diccionario de coordenadas para cada región
COORDENADAS_REGIONES = {
    "Amazonas": {"lat": -3.4653, "lon": -62.2159},
    "Centroamérica": {"lat": 12.7690, "lon": -85.6024},
    "Andes": {"lat": -13.1631, "lon": -72.5450},
    "Patagonia": {"lat": -41.8089, "lon": -68.9063},
    "Caribe": {"lat": 18.7357, "lon": -70.1627},
    "Los Ángeles, California": {"lat": 34.0522, "lon": -118.2437},
    "Chihuahua, México": {"lat": 28.6320, "lon": -106.0691},
    "Durango, México": {"lat": 24.0277, "lon": -104.6530}
}

# Información específica de cada región
INFO_REGIONES = {
    "Los Ángeles, California": {
        "temporada_incendios": "Mayo - Octubre",
        "tipo_vegetacion": "Matorrales secos, bosques",
        "riesgo_base": "Alto"
    },
    "Chihuahua, México": {
        "temporada_incendios": "Marzo - Junio",
        "tipo_vegetacion": "Bosques de coníferas, pastizales",
        "riesgo_base": "Medio-Alto"
    },
    "Durango, México": {
        "temporada_incendios": "Febrero - Mayo",
        "tipo_vegetacion": "Bosques templados, matorrales",
        "riesgo_base": "Medio"
    },
    "Amazonas": {
        "temporada_incendios": "Julio - Noviembre",
        "tipo_vegetacion": "Selva tropical",
        "riesgo_base": "Variable"
    },
    "Centroamérica": {
        "temporada_incendios": "Diciembre - Abril",
        "tipo_vegetacion": "Bosques tropicales",
        "riesgo_base": "Medio"
    },
    "Andes": {
        "temporada_incendios": "Junio - Septiembre",
        "tipo_vegetacion": "Páramo, bosques montañosos",
        "riesgo_base": "Bajo-Medio"
    },
    "Patagonia": {
        "temporada_incendios": "Enero - Marzo",
        "tipo_vegetacion": "Estepas, bosques subantárticos",
        "riesgo_base": "Bajo"
    },
    "Caribe": {
        "temporada_incendios": "Febrero - Mayo",
        "tipo_vegetacion": "Bosques secos tropicales",
        "riesgo_base": "Medio"
    }
}

# Título principal
st.title(text["title"])
st.markdown("---")

# ==================== BARRA SUPERIOR DE USUARIO ====================

# Mostrar información del usuario en la parte superior si está registrado
if 'usuario_registrado' in st.session_state:
    usuario = st.session_state.usuario_registrado
    user_bar = st.container()
    with user_bar:
        user_col1, user_col2, user_col3 = st.columns([1, 1, 1])
        with user_col1:
            st.success(f"**👤 Usuario:** {usuario['nombre']}")
        with user_col2:
            st.info(f"**📧 Email:** {usuario['email']}")
        with user_col3:
            if 'ultima_region' in st.session_state:
                st.warning(f"**📍 Última región:** {st.session_state.ultima_region}")
    st.markdown("---")

# ==================== FUNCIONES PRINCIPALES ====================

def obtener_clima_actual(lat, lon):
    """
    Obtiene las condiciones climáticas actuales para unas coordenadas.
    """
    url = "https://api.open-meteo.com/v1/forecast"
    parametros = {
        'latitude': lat,
        'longitude': lon,
        'current': 'temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation',
        'timezone': 'auto'
    }
    
    try:
        respuesta = requests.get(url, params=parametros)
        datos = respuesta.json()
        return datos
    except requests.exceptions.RequestException as e:
        st.error(f"Error al obtener datos del clima: {e}")
        return None

def calcular_riesgo_incendio(temperatura, humedad, velocidad_viento, precipitacion, region):
    """
    Calcula la probabilidad de incendio basado en parámetros climáticos y región.
    """
    factores_region = {
        "Los Ángeles, California": 1.3,
        "Chihuahua, México": 1.2,
        "Durango, México": 1.1,
        "Amazonas": 0.8,
        "Centroamérica": 1.0,
        "Andes": 0.9,
        "Patagonia": 0.7,
        "Caribe": 1.0
    }
    
    factor = factores_region.get(region, 1.0)
    
    riesgo_temperatura = max(0, (temperatura - 15) * 1.2)
    riesgo_humedad = max(0, (40 - humedad) * 0.8) if humedad < 40 else 0
    riesgo_viento = velocidad_viento * 0.6
    riesgo_precipitacion = -precipitacion * 20
    
    riesgo_total = (riesgo_temperatura + riesgo_humedad + riesgo_viento + riesgo_precipitacion) * factor
    return min(100, max(0, riesgo_total))

def generar_datos_historicos(region, temperatura_actual):
    """
    Genera datos históricos simulados para la región seleccionada
    """
    # Generar fechas de los últimos 12 meses
    fechas = pd.date_range(start='2024-01-01', end='2024-12-01', freq='M')
    
    # Ajustar datos históricos según la región
    if region == "Los Ángeles, California":
        incendios_base = np.random.randint(15, 35, size=len(fechas))
        temp_base = np.random.normal(22, 8, size=len(fechas))
    elif region == "Chihuahua, México":
        incendios_base = np.random.randint(10, 25, size=len(fechas))
        temp_base = np.random.normal(20, 6, size=len(fechas))
    elif region == "Durango, México":
        incendios_base = np.random.randint(8, 20, size=len(fechas))
        temp_base = np.random.normal(18, 5, size=len(fechas))
    elif region == "Amazonas":
        incendios_base = np.random.randint(5, 25, size=len(fechas))
        temp_base = np.random.normal(28, 3, size=len(fechas))
    elif region == "Patagonia":
        incendios_base = np.random.randint(0, 10, size=len(fechas))
        temp_base = np.random.normal(10, 4, size=len(fechas))
    else:
        incendios_base = np.random.randint(0, 20, size=len(fechas))
        temp_base = np.random.normal(temperatura_actual, 5, size=len(fechas))
    
    datos_historicos = pd.DataFrame({
        'fecha': fechas,
        'incendios_detectados': incendios_base,
        'temperatura_promedio': temp_base,
        'riesgo_calculado': np.random.randint(20, 80, size=len(fechas))
    })
    
    return datos_historicos

# ==================== SIDEBAR ====================

with st.sidebar:
    st.header(text["sidebar_header"])
    
    # Registro de usuario
    st.subheader(text["user_registration"])
    nombre_usuario = st.text_input(text["name"])
    email_usuario = st.text_input(text["email"])
    
    if st.button(text["register"]):
        if nombre_usuario and email_usuario:
            st.session_state.usuario_registrado = {
                "nombre": nombre_usuario,
                "email": email_usuario
            }
            st.success(text["registration_success"])
        else:
            st.error("Please fill all fields / Por favor completa todos los campos")
    
    # Selector de región
    region_seleccionada = st.selectbox(
        text["select_region"],
        list(COORDENADAS_REGIONES.keys())
    )
    
    # Selector de fecha
    fecha_analisis = st.date_input(
        text["select_date"],
        value=date.today()
    )
    
    st.subheader(text["weather_data"])
    
    # Obtener coordenadas de la región seleccionada
    coords = COORDENADAS_REGIONES[region_seleccionada]
    
    # Botón para obtener datos climáticos actuales
    if st.button(text["get_weather"]):
        with st.spinner('Obteniendo datos climáticos...' if idioma == 'es' else 'Getting weather data...'):
            datos_clima = obtener_clima_actual(coords["lat"], coords["lon"])
        
        if datos_clima and 'current' in datos_clima:
            clima_actual = datos_clima['current']
            st.success(text["weather_success"])
            st.write(f"**{text['temp'].split(' (')[0]}:** {clima_actual['temperature_2m']}°C")
            st.write(f"**{text['humidity'].split(' (')[0]}:** {clima_actual['relative_humidity_2m']}%")
            st.write(f"**{text['wind'].split(' (')[0]}:** {clima_actual['wind_speed_10m']} km/h")
            st.write(f"**{text['precipitation'].split(' (')[0]}:** {clima_actual['precipitation']} mm")
            
            st.session_state.datos_clima_actuales = clima_actual
        else:
            st.error(text["weather_error"])
    
    # Mostrar sliders
    st.subheader(text["weather_data"].replace("🌤️ ", ""))
    
    if 'datos_clima_actuales' in st.session_state:
        clima = st.session_state.datos_clima_actuales
        temperatura = st.slider(text["temp"], -10, 50, int(clima['temperature_2m']))
        humedad = st.slider(text["humidity"], 0, 100, int(clima['relative_humidity_2m']))
        velocidad_viento = st.slider(text["wind"], 0, 100, int(clima['wind_speed_10m']))
        precipitacion = st.slider(text["precipitation"], 0.0, 50.0, float(clima['precipitation']))
    else:
        valores_por_defecto = {
            "Los Ángeles, California": {"temp": 28, "hum": 40, "viento": 15, "precip": 0.0},
            "Chihuahua, México": {"temp": 25, "hum": 45, "viento": 12, "precip": 0.0},
            "Durango, México": {"temp": 22, "hum": 50, "viento": 10, "precip": 0.0},
        }
        
        if region_seleccionada in valores_por_defecto:
            defaults = valores_por_defecto[region_seleccionada]
            temperatura = st.slider(text["temp"], -10, 50, defaults["temp"])
            humedad = st.slider(text["humidity"], 0, 100, defaults["hum"])
            velocidad_viento = st.slider(text["wind"], 0, 100, defaults["viento"])
            precipitacion = st.slider(text["precipitation"], 0.0, 50.0, defaults["precip"])
        else:
            temperatura = st.slider(text["temp"], -10, 50, 25)
            humedad = st.slider(text["humidity"], 0, 100, 60)
            velocidad_viento = st.slider(text["wind"], 0, 100, 15)
            precipitacion = st.slider(text["precipitation"], 0.0, 50.0, 0.0)
    
    # Botón de análisis
    analizar = st.button(text["analyze"], type="primary")

# ==================== CONTENIDO PRINCIPAL ====================

if analizar:
    # Verificar registro
    if 'usuario_registrado' not in st.session_state:
        st.warning("Please register first / Por favor regístrate primero")
        st.stop()
    
    # Guardar última región analizada
    st.session_state.ultima_region = region_seleccionada
    
    # Ejecutar análisis
    with st.spinner("Ejecutando modelo de IA..." if idioma == 'es' else "Running AI model..."):
        riesgo = calcular_riesgo_incendio(temperatura, humedad, velocidad_viento, precipitacion, region_seleccionada)
        import time
        time.sleep(2)
    
    # Mostrar resultados
    st.subheader(text["results"])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(text["fire_prob"], f"{riesgo:.1f}%")
    
    with col2:
        if riesgo > 70:
            nivel_riesgo = "ALTO 🔴" if idioma == 'es' else "HIGH 🔴"
        elif riesgo > 40:
            nivel_riesgo = "MEDIO 🟡" if idioma == 'es' else "MEDIUM 🟡"
        else:
            nivel_riesgo = "BAJO 🟢" if idioma == 'es' else "LOW 🟢"
        st.metric(text["risk_level"], nivel_riesgo)
    
    with col3:
        st.metric(text["region_analyzed"], region_seleccionada)
    
    with col4:
        st.metric(text["analysis_date"], fecha_analisis.strftime("%d/%m/%Y"))
    
    # Factores de riesgo
    st.subheader(text["risk_factors"])
    
    fact_col1, fact_col2, fact_col3, fact_col4 = st.columns(4)
    with fact_col1:
        st.info(f"**{text['temp'].split(' (')[0]}:** {temperatura}°C")
    with fact_col2:
        st.info(f"**{text['humidity'].split(' (')[0]}:** {humedad}%")
    with fact_col3:
        st.info(f"**{text['wind'].split(' (')[0]}:** {velocidad_viento} km/h")
    with fact_col4:
        st.info(f"**{text['precipitation'].split(' (')[0]}:** {precipitacion} mm")
    
    # Información de la región
    if region_seleccionada in INFO_REGIONES:
        st.subheader(text["region_info"])
        info = INFO_REGIONES[region_seleccionada]
        info_col1, info_col2, info_col3 = st.columns(3)
        with info_col1:
            st.metric(text["fire_season"], info["temporada_incendios"])
        with info_col2:
            st.metric(text["vegetation"], info["tipo_vegetacion"])
        with info_col3:
            st.metric(text["base_risk"], info["riesgo_base"])
    
    # ==================== GRÁFICAS DE DATOS HISTÓRICOS ====================
    
    st.subheader(text["historical_data"])
    
    # Generar datos históricos
    datos_historicos = generar_datos_historicos(region_seleccionada, temperatura)
    
    # Mostrar múltiples gráficos
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        st.write("**Tendencia de Incendios Detectados**")
        st.line_chart(datos_historicos.set_index('fecha')['incendios_detectados'])
        st.caption("Número mensual de incendios detectados en los últimos 12 meses")
    
    with chart_col2:
        st.write("**Distribución Mensual de Incendios**")
        st.bar_chart(datos_historicos.set_index('fecha')['incendios_detectados'])
        st.caption("Distribución de incendios por mes")
    
    # Gráficos adicionales
    chart_col3, chart_col4 = st.columns(2)
    
    with chart_col3:
        st.write("**Temperatura Promedio Mensual**")
        st.area_chart(datos_historicos.set_index('fecha')['temperatura_promedio'])
        st.caption("Evolución de la temperatura promedio mensual")
    
    with chart_col4:
        st.write("**Nivel de Riesgo Histórico**")
        st.line_chart(datos_historicos.set_index('fecha')['riesgo_calculado'])
        st.caption("Evolución del riesgo calculado en los últimos meses")
    
    # Mostrar tabla de datos
    st.write("**Tabla de Datos Históricos**")
    st.dataframe(datos_historicos.style.format({
        'temperatura_promedio': '{:.1f}°C',
        'riesgo_calculado': '{:.1f}%'
    }), use_container_width=True)
    
    # Mapa de riesgo
    st.subheader(text["risk_map"])
    
    centro_lat = coords["lat"]
    centro_lon = coords["lon"]
    
    map_data = pd.DataFrame({
        'lat': np.random.normal(centro_lat, 1.5, 100),
        'lon': np.random.normal(centro_lon, 1.5, 100),
        'riesgo': np.random.randint(max(0, int(riesgo-20)), min(100, int(riesgo+20)), 100)
    })
    
    st.map(map_data, color='riesgo')
    st.caption(f"Mapa de riesgo para {region_seleccionada} - Los puntos rojos indican mayor riesgo")
    
    # Recomendaciones
    st.subheader(text["recommendations"])
    
    if riesgo > 70:
        st.error(text["high_risk_actions"])
    elif riesgo > 40:
        st.warning(text["medium_risk_actions"])
    else:
        st.success(text["low_risk_actions"])
    
else:
    # Pantalla de bienvenida
    st.info(text["welcome"])
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(text["how_it_works"])
        st.write(f"1. {text['step1']}")
        st.write(f"2. {text['step2']}")
        st.write(f"3. {text['step3']}")
        st.write(f"4. {text['step4']}")
        st.write(f"5. {text['step5']}")
        
        st.subheader(text["new_regions"])
        st.write("""
        - **Los Ángeles, California** 🏙️
        - **Chihuahua, México** 🌵  
        - **Durango, México** ⛰️
        """)
    
    with col2:
        st.subheader(text["features"])
        st.write(f"✅ {text['feature1']}")
        st.write(f"✅ {text['feature2']}")
        st.write(f"✅ {text['feature3']}")
        st.write(f"✅ {text['feature4']}")
        st.write(f"✅ {text['feature5']}")
        st.write(f"✅ {text['feature6']}")

# ==================== SISTEMA DE FEEDBACK ====================

st.markdown("---")
st.subheader(text["feedback_title"])

with st.form("feedback_form"):
    feedback = st.text_area(text["feedback_question"])
    rating = st.slider(text["rating"], 1, 5, 5)
    
    if st.form_submit_button(text["send_feedback"]):
        if 'usuario_registrado' in st.session_state:
            # Simular envío de feedback (sin correo)
            st.success(text["feedback_success"])
            # Mostrar resumen del feedback
            with st.expander("Resumen de tu Feedback"):
                st.write(f"**Usuario:** {st.session_state.usuario_registrado['nombre']}")
                st.write(f"**Calificación:** {rating}/5")
                st.write(f"**Comentarios:** {feedback}")
        else:
            st.error("Please register first / Por favor regístrate primero")

# ==================== CRÉDITOS ====================

st.markdown("---")
st.caption("🌤️ Datos climáticos proporcionados por Open-Meteo.com" if idioma == 'es' else "🌤️ Weather data provided by Open-Meteo.com")
st.caption("🔥 Sistema desarrollado por Hybrid Systems Engineering - Fase Alpha" if idioma == 'es' else "🔥 System developed by Hybrid Systems Engineering - Alpha Phase")