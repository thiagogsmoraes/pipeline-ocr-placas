"""Gabarito das placas do dataset para cálculo da porcentagem de acerto."""

GABARITO = {
    "1.JPG":  "IFA1T95",
    "2.JPG":  "TAD0P66",
    "3.JPG":  "IYZ2Z18",
    "4.JPG":  "QOW9N47",
    "5.JPG":  "USQ0T32",
    "6.JPG":  "TYL3X75",
    "7.JPG":  "GXQ2J95",
    "8.JPG":  "XHY6U29",
    "9.JPG":  "AOA4J16",
    "10.JPG": "PDU7G22",
    "11.JPG": "MNL3U98",
    "12.JPG": "JET7G88",
    "13.JPG": "ABP8Q89",
    "14.JPG": "PHI8H00",
    "15.JPG": "THY7E19",
    "16.JPG": "UHK5055",
    "17.JPG": "NZQ3M77",
    "18.JPG": "XDA5E50",
    "19.JPG": "ESI4I93",
    "20.JPG": "TGG1D44",
}


def comparar_placa(predita: str, real: str):
    """
    Compara placa predita com a real.
    Retorna (acertos, total, acerto_total_bool).
    - acertos: nº de caracteres corretos na posição certa (0 se tamanhos diferentes).
    - total: 7 (tamanho padrão da placa).
    - acerto_total_bool: True se a placa inteira bateu.
    """
    real = (real or "").upper()
    predita = (predita or "").upper()
    total = len(real)
    if len(predita) != total:
        return 0, total, False
    acertos = sum(1 for a, b in zip(predita, real) if a == b)
    return acertos, total, acertos == total
