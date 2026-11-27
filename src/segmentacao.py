"""
Módulo de segmentação de placas veiculares.

Estratégia: detecta a faixa azul característica do padrão Mercosul em HSV
e, a partir dela, estima o bounding box da placa inteira. Em seguida,
valida o candidato com critérios de aspecto, brilho e densidade de texto
para descartar falsos positivos (trim, sombras, reflexos do carro).
"""

import cv2
import numpy as np


# --- Parâmetros de validação do bbox da placa inteira -----------------------
# A razão de aspecto típica Mercosul é ~3:1, mas aceitamos 1.5-10 porque
# o fator de expansão a partir da faixa azul pode variar bastante.
ASPECT_MIN = 1.5
ASPECT_MAX = 10.0
# A placa ocupa de 0.5% a 95% da imagem (0.5% para fotos distantes).
AREA_MIN_FRAC = 0.005
AREA_MAX_FRAC = 0.95

# Faixa HSV do azul Mercosul (azul saturado, meio-escuro).
AZUL_HSV_BAIXO = np.array([95, 100, 50], dtype=np.uint8)
AZUL_HSV_ALTO = np.array([130, 255, 255], dtype=np.uint8)


def _recortar_corpo(imagem_bgr: np.ndarray, bbox):
    """Recorta a parte inferior do bbox (corpo da placa onde ficam os caracteres)."""
    x, y, w, h = bbox
    altura, largura = imagem_bgr.shape[:2]
    # Pula o terço superior (faixa azul) para analisar só o corpo branco.
    y0 = max(0, y + int(h * 0.35))
    y1 = min(altura, y + h)
    x0 = max(0, x)
    x1 = min(largura, x + w)
    if y1 <= y0 or x1 <= x0:
        return None
    return imagem_bgr[y0:y1, x0:x1]


def _brilho_corpo_placa(imagem_bgr: np.ndarray, bbox) -> float:
    """Brilho médio do corpo da placa (0-255). Placa Mercosul tem fundo branco."""
    corpo = _recortar_corpo(imagem_bgr, bbox)
    if corpo is None:
        return 0.0
    cinza = cv2.cvtColor(corpo, cv2.COLOR_BGR2GRAY)
    return float(cinza.mean())


def _densidade_texto_corpo(imagem_bgr: np.ndarray, bbox) -> float:
    """
    Mede a fração de pixels "tipo-texto" no corpo da placa.
    Usa blackhat morfológico (realça caracteres escuros sobre fundo claro)
    seguido de binarização Otsu. Placa real tem densidade moderada; trim
    de carro tem densidade ~zero; áreas texturizadas aleatórias (sombras,
    calçamento) têm densidade altíssima.
    """
    corpo = _recortar_corpo(imagem_bgr, bbox)
    if corpo is None or corpo.size == 0:
        return 0.0
    cinza = cv2.cvtColor(corpo, cv2.COLOR_BGR2GRAY)
    # Kernel horizontal largo e baixo: ressalta traços de caracteres.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    blackhat = cv2.morphologyEx(cinza, cv2.MORPH_BLACKHAT, kernel)
    _, binario = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float((binario > 0).mean())


def _validar(imagem_bgr: np.ndarray, bbox) -> bool:
    """Valida se o bbox candidato tem características de uma placa real."""
    x, y, w, h = bbox
    altura, largura = imagem_bgr.shape[:2]
    if h == 0 or w == 0:
        return False
    aspecto = w / float(h)
    area_frac = (w * h) / float(altura * largura)
    # Filtros geométricos.
    if not (ASPECT_MIN <= aspecto <= ASPECT_MAX):
        return False
    if not (AREA_MIN_FRAC <= area_frac <= AREA_MAX_FRAC):
        return False
    # Filtro de brilho: corpo da placa deve ser claro (fundo branco).
    if _brilho_corpo_placa(imagem_bgr, bbox) < 50:
        return False
    # Filtro de densidade: muito baixa = trim liso; muito alta = textura
    # aleatória (sombra/calçamento), não caracteres isolados.
    densidade = _densidade_texto_corpo(imagem_bgr, bbox)
    if densidade < 0.015 or densidade > 0.20:
        return False
    return True


def _candidato_por_faixa_azul(imagem_bgr: np.ndarray):
    """
    Procura a faixa azul do Mercosul e, a partir dela, estima o bbox da placa.
    Retorna (x, y, w, h) ou None.
    """
    altura, largura = imagem_bgr.shape[:2]

    # 1. Converte para HSV e isola o azul da banda Mercosul.
    hsv = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2HSV)
    mascara = cv2.inRange(hsv, AZUL_HSV_BAIXO, AZUL_HSV_ALTO)

    # 2. Fechamento horizontal: fecha pequenas falhas (ex.: a bandeira do
    #    Brasil no canto direito quebra a faixa, e isso une tudo de volta).
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 3))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel_h, iterations=2)

    # 3. Encontra contornos e filtra os que parecem uma faixa de banner.
    contornos, _ = cv2.findContours(
        mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    melhores = []
    for c in contornos:
        x, y, w, h = cv2.boundingRect(c)
        if h == 0 or w == 0:
            continue
        aspecto = w / float(h)
        # Faixa tem aspecto alto (longa e fina), mas evitamos linhas-ruído.
        if aspecto < 6.0 or aspecto > 35.0:
            continue
        # Largura mínima: 15% da imagem (evita pequenos fragmentos azuis).
        if w < 0.15 * largura:
            continue
        # Altura máxima da faixa: 15% da imagem (não é um bloco grande).
        if h > 0.15 * altura:
            continue
        # Altura mínima absoluta: 6 pixels (abaixo disso é ruído de borda).
        if h < 6:
            continue
        # Faixa muito próxima da borda superior é usualmente ruído.
        if y < 0.02 * altura:
            continue
        melhores.append((x, y, w, h))

    if not melhores:
        return None

    # 4. Para cada faixa candidata, tenta vários fatores de expansão vertical.
    #    A faixa azul ocupa ~1/3 superior da placa, mas a proporção varia
    #    dependendo do quanto da banda foi detectada (às vezes só a tira azul
    #    sólida é pega, sem o "MERCOSUL" escrito, o que reduz a altura).
    FATORES_EXPANSAO = (3.3, 4.5, 6.0, 8.0)
    validos = []
    for x, y, w, h in melhores:
        for fator in FATORES_EXPANSAO:
            h_placa = int(h * fator)
            bbox = (x, y, w, min(h_placa, altura - y))
            if _validar(imagem_bgr, bbox):
                densidade = _densidade_texto_corpo(imagem_bgr, bbox)
                validos.append((bbox, densidade))
                break  # Para esta faixa, aceita o primeiro fator válido.

    if not validos:
        return None

    # 5. Ranking final: escolhe o candidato com maior densidade de texto.
    #    Placas reais têm caracteres (densidade ~0.03-0.10); falsos positivos
    #    que passaram pelos filtros têm densidade menor.
    validos.sort(key=lambda t: t[1], reverse=True)
    return validos[0][0]


def localizar_placa(imagem_bgr: np.ndarray):
    """Localiza a placa na imagem. Retorna (x,y,w,h) ou None."""
    return _candidato_por_faixa_azul(imagem_bgr)


def extrair_placa(imagem_bgr: np.ndarray, bbox=None, margem: int = 6) -> np.ndarray:
    """
    Recorta a região da placa a partir do bbox. Se a segmentação falhar,
    devolve a imagem completa (fallback) para que o OCR ainda possa tentar.
    """
    if bbox is None:
        bbox = localizar_placa(imagem_bgr)
    if bbox is None:
        return imagem_bgr.copy()
    x, y, w, h = bbox
    altura, largura = imagem_bgr.shape[:2]
    # Pequena margem para não cortar bordas dos caracteres.
    x0 = max(0, x - margem)
    y0 = max(0, y - margem)
    x1 = min(largura, x + w + margem)
    y1 = min(altura, y + h + margem)
    return imagem_bgr[y0:y1, x0:x1].copy()
