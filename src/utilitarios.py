"""
Funções utilitárias compartilhadas entre os pipelines.
Inclui leitura/escrita de imagem compatível com caminhos Unicode,
normalização de texto do OCR e extração de candidatos de placa.
"""

import os
import re
import cv2
import numpy as np


# --- Leitura/escrita de imagem com suporte a caminhos Unicode -----------------
# No Windows, cv2.imread/cv2.imwrite não funcionam com caminhos que contêm
# caracteres acentuados (ex.: "placas_exercício"). Usamos open + imdecode
# para contornar isso, que funciona em qualquer sistema operacional.

def imread_unicode(caminho: str, flags: int = cv2.IMREAD_COLOR):
    """cv2.imread com suporte a caminhos com caracteres acentuados."""
    try:
        with open(caminho, "rb") as f:
            buffer = np.frombuffer(f.read(), dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, flags)


def imwrite_unicode(caminho: str, imagem) -> bool:
    """cv2.imwrite com suporte a caminhos com caracteres acentuados."""
    ext = os.path.splitext(caminho)[1]
    if not ext:
        ext = ".jpg"
    ok, buffer = cv2.imencode(ext, imagem)
    if not ok:
        return False
    try:
        with open(caminho, "wb") as f:
            f.write(buffer.tobytes())
        return True
    except OSError:
        return False


# --- Limpeza e normalização de texto ------------------------------------------
# Caracteres válidos em placas brasileiras (letras maiúsculas e dígitos).
CARACTERES_VALIDOS = re.compile(r"[A-Z0-9]")


def limpar_texto_ocr(texto: str) -> str:
    """
    Normaliza o texto do OCR: converte para maiúsculas e mantém só A-Z e 0-9.
    Remove pontuação, espaços e qualquer ruído do OCR.
    """
    if not texto:
        return ""
    texto = texto.upper()
    return "".join(CARACTERES_VALIDOS.findall(texto))


def remover_prefixo_pais(texto_limpo: str) -> str:
    """Remove o 'BR' do início (prefixo do padrão Mercosul)."""
    if texto_limpo.startswith("BR"):
        return texto_limpo[2:]
    return texto_limpo


# --- Correção de confusões típicas de OCR -------------------------------------
# Mapas de substituição quando o OCR confunde letra/número em determinada
# posição (a posição é que diz se devia ser letra ou número).
LETRA_PARA_NUMERO = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
                     "S": "5", "B": "8", "Z": "2", "T": "7", "A": "4"}
NUMERO_PARA_LETRA = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z",
                     "7": "T", "4": "A"}


def _corrigir_para_padrao(sete_chars: str) -> str:
    """
    Aplica correções de confusão OCR para forçar o padrão Mercosul LLLNLNN.
    Posições 0,1,2,4 devem ser letras; posições 3,5,6 devem ser dígitos.
    """
    if len(sete_chars) != 7:
        return sete_chars
    posicoes_letra = (0, 1, 2, 4)
    posicoes_numero = (3, 5, 6)
    corrigido = list(sete_chars)
    for i in posicoes_letra:
        if corrigido[i].isdigit():
            corrigido[i] = NUMERO_PARA_LETRA.get(corrigido[i], corrigido[i])
    for i in posicoes_numero:
        if corrigido[i].isalpha():
            corrigido[i] = LETRA_PARA_NUMERO.get(corrigido[i], corrigido[i])
    return "".join(corrigido)


def extrair_candidato_placa(texto_limpo: str) -> str:
    """
    Tenta extrair uma substring de 7 caracteres com o padrão de placa:
        - Mercosul: LLLNLNN (3 letras, 1 dígito, 1 letra, 2 dígitos);
        - Antigo:   LLLNNNN (3 letras, 4 dígitos).
    Se não casa diretamente, tenta aplicar correções OCR.
    """
    base = remover_prefixo_pais(texto_limpo)

    padrao_mercosul = re.compile(r"[A-Z]{3}[0-9][A-Z][0-9]{2}")
    padrao_antigo = re.compile(r"[A-Z]{3}[0-9]{4}")

    # Primeira tentativa: casamento exato.
    for padrao in (padrao_mercosul, padrao_antigo):
        m = padrao.search(base)
        if m:
            return m.group(0)

    # Segunda tentativa: janelas de 7 caracteres com correções OCR.
    for inicio in range(0, len(base) - 6):
        sete = base[inicio:inicio + 7]
        corrigido = _corrigir_para_padrao(sete)
        if padrao_mercosul.fullmatch(corrigido) or padrao_antigo.fullmatch(corrigido):
            return corrigido

    return base


def listar_imagens(diretorio: str):
    """Lista imagens do diretório em ordem natural (1, 2, ..., 10, 11, ...)."""
    exts = {".jpg", ".jpeg", ".png"}
    arquivos = [
        f for f in os.listdir(diretorio)
        if os.path.splitext(f)[1].lower() in exts
    ]

    def chave(nome):
        base, _ = os.path.splitext(nome)
        try:
            return (0, int(base))
        except ValueError:
            return (1, base)

    arquivos.sort(key=chave)
    return arquivos
