"""
Módulo de pré-processamento das placas extraídas para melhorar o OCR.

Geramos várias variantes de pré-processamento e aplicamos OCR em todas
elas, deixando o pipeline escolher a que produz o melhor resultado.
A ideia é que cada técnica funciona melhor em cenários diferentes
(iluminação, marca d'água, sombra, etc.), então rodar várias é mais
robusto do que escolher uma só a priori.
"""

import cv2
import numpy as np


def _redimensionar_para_altura(imagem: np.ndarray, altura_alvo: int = 120) -> np.ndarray:
    """
    Redimensiona a imagem mantendo a razão de aspecto, com altura alvo fixa.
    Tesseract e EasyOCR funcionam melhor com caracteres de 30-60 px de altura,
    então ampliamos a placa para que os caracteres fiquem nesse tamanho.
    """
    if imagem.shape[0] == 0:
        return imagem
    escala = altura_alvo / float(imagem.shape[0])
    nova_largura = max(1, int(imagem.shape[1] * escala))
    # INTER_CUBIC faz interpolação suave, boa para texto na ampliação.
    return cv2.resize(imagem, (nova_largura, altura_alvo), interpolation=cv2.INTER_CUBIC)


def variante_cinza_simples(placa_bgr: np.ndarray) -> np.ndarray:
    """Conversão para cinza + ampliação. Variante mais simples (baseline)."""
    cinza = cv2.cvtColor(placa_bgr, cv2.COLOR_BGR2GRAY)
    return _redimensionar_para_altura(cinza, 120)


def variante_otsu(placa_bgr: np.ndarray) -> np.ndarray:
    """
    Binarização global por Otsu, após blur leve.
    Funciona bem em placas com iluminação uniforme e bom contraste.
    """
    cinza = cv2.cvtColor(placa_bgr, cv2.COLOR_BGR2GRAY)
    cinza = _redimensionar_para_altura(cinza, 140)
    # Blur suave reduz ruído de compressão JPEG antes do threshold.
    cinza = cv2.GaussianBlur(cinza, (3, 3), 0)
    _, binario = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binario


def variante_adaptativa(placa_bgr: np.ndarray) -> np.ndarray:
    """
    Threshold adaptativo: calcula um limiar local para cada região.
    Lida melhor com iluminação irregular (metade clara/metade escura).
    """
    cinza = cv2.cvtColor(placa_bgr, cv2.COLOR_BGR2GRAY)
    cinza = _redimensionar_para_altura(cinza, 140)
    # Blur mediano preserva bordas dos caracteres melhor que gaussiano.
    cinza = cv2.medianBlur(cinza, 3)
    binario = cv2.adaptiveThreshold(
        cinza, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31, C=15,
    )
    return binario


def variante_clahe_otsu(placa_bgr: np.ndarray) -> np.ndarray:
    """
    CLAHE (equalização adaptativa de histograma) antes do Otsu.
    Melhora o contraste local, ótimo para placas com baixo contraste
    ou marca d'água densa.
    """
    cinza = cv2.cvtColor(placa_bgr, cv2.COLOR_BGR2GRAY)
    cinza = _redimensionar_para_altura(cinza, 140)
    # CLAHE equaliza o histograma em pequenas janelas (8x8) com clipLimit.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalizada = clahe.apply(cinza)
    _, binario = cv2.threshold(
        equalizada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # Abertura: remove pixels ruído isolados sem comer os traços.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binario = cv2.morphologyEx(binario, cv2.MORPH_OPEN, kernel, iterations=1)
    return binario


def variante_cinza_invertida(placa_bgr: np.ndarray) -> np.ndarray:
    """
    Binarização com polaridade invertida (texto claro sobre fundo escuro).
    Em alguns casos o OCR acerta mais com esta polaridade; útil também
    para placas antigas onde o esquema é invertido.
    """
    cinza = cv2.cvtColor(placa_bgr, cv2.COLOR_BGR2GRAY)
    cinza = _redimensionar_para_altura(cinza, 140)
    _, binario = cv2.threshold(
        cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return binario


def gerar_variantes(placa_bgr: np.ndarray):
    """
    Retorna lista de pares (nome, imagem) com todas as variantes.
    O pipeline roda OCR em cada uma e escolhe o melhor resultado.
    """
    return [
        ("cinza", variante_cinza_simples(placa_bgr)),
        ("otsu", variante_otsu(placa_bgr)),
        ("adaptativa", variante_adaptativa(placa_bgr)),
        ("clahe_otsu", variante_clahe_otsu(placa_bgr)),
        ("cinza_invertida", variante_cinza_invertida(placa_bgr)),
    ]
