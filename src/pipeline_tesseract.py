"""
Pipeline completo de reconhecimento de placas veiculares com Tesseract OCR.

Etapas:
    1. Carrega cada imagem do dataset.
    2. Segmenta a placa (segmentacao.py) ou usa a imagem toda como fallback.
    3. Salva o recorte em placas_extraidas/.
    4. Gera 5 variantes de pré-processamento (preprocessamento.py).
    5. Aplica Tesseract em todas as variantes e escolhe o melhor resultado.
    6. Compara com o gabarito e calcula porcentagem de acerto.
    7. Grava resultados individuais e consolidado em resultados/tesseract/.

Uso: python src/pipeline_tesseract.py
"""

import os
import shutil
import sys
import cv2
import pytesseract

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)


def _configurar_tesseract():
    """
    Localiza o binário do Tesseract. No Windows o instalador oficial
    não adiciona ao PATH, então procuramos nos caminhos padrão.
    """
    if shutil.which("tesseract"):
        return
    candidatos = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
        os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for c in candidatos:
        if os.path.isfile(c):
            pytesseract.pytesseract.tesseract_cmd = c
            print(f"[info] Tesseract encontrado em: {c}")
            return
    print(
        "[ERRO] O executável do Tesseract não foi encontrado.\n"
        "       Instale pelo link oficial (Windows): "
        "https://github.com/UB-Mannheim/tesseract/wiki\n"
        "       Caminho padrão esperado: C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
    )


_configurar_tesseract()

from segmentacao import localizar_placa, extrair_placa  # noqa: E402
from preprocessamento import gerar_variantes  # noqa: E402
from utilitarios import (  # noqa: E402
    limpar_texto_ocr,
    extrair_candidato_placa,
    listar_imagens,
    imread_unicode,
    imwrite_unicode,
)
from gabarito import GABARITO, comparar_placa  # noqa: E402


# Caracteres permitidos na saída (A-Z e 0-9).
WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
# --oem 3  : usa o motor LSTM moderno.
# --psm 7  : trata a imagem como uma única linha de texto (ideal p/ crop da placa).
# --psm 11 : texto esparso, usado quando rodamos sobre a imagem completa.
CFG_LINHA = f"--oem 3 --psm 7 -c tessedit_char_whitelist={WHITELIST}"
CFG_ESPARSO = f"--oem 3 --psm 11 -c tessedit_char_whitelist={WHITELIST}"


def _tesseract(imagem, config: str) -> str:
    """Executa Tesseract sobre uma imagem; retorna string vazia em erro."""
    try:
        return pytesseract.image_to_string(imagem, config=config)
    except Exception as e:
        print(f"    [aviso] Tesseract falhou: {e}")
        return ""


def _gerar_resultados(imagem_bgr, origem: str, config: str):
    """Aplica todas as variantes de pré-processamento e roda Tesseract em cada uma."""
    variantes = gerar_variantes(imagem_bgr)
    resultados = []
    for nome_var, img_var in variantes:
        texto = _tesseract(img_var, config)
        resultados.append((f"{origem}/{nome_var}", texto))
    return resultados


def escolher_melhor_resultado(resultados):
    """
    Dentre todas as tentativas, seleciona a melhor saída:
      1. Prioriza resultados que casam com o padrão de placa brasileira.
      2. Se nada casa, devolve o texto alfanumérico mais longo.
    """
    casamentos = []
    for nome, texto_bruto in resultados:
        limpo = limpar_texto_ocr(texto_bruto)
        placa = extrair_candidato_placa(limpo)
        if len(placa) == 7:
            casamentos.append((nome, placa, texto_bruto))

    if casamentos:
        # Entre os casamentos, prefere o texto com menos ruído em volta.
        casamentos.sort(key=lambda t: len(limpar_texto_ocr(t[2])))
        return casamentos[0]

    melhor = ("", "", "")
    melhor_tam = -1
    for nome, texto_bruto in resultados:
        limpo = limpar_texto_ocr(texto_bruto)
        if len(limpo) > melhor_tam:
            melhor_tam = len(limpo)
            melhor = (nome, limpo, texto_bruto)
    return melhor


def processar_dataset(dir_dataset: str, dir_placas: str, dir_resultados: str):
    """Processa todas as imagens do dataset com o pipeline Tesseract."""
    os.makedirs(dir_placas, exist_ok=True)
    os.makedirs(dir_resultados, exist_ok=True)

    arquivos = listar_imagens(dir_dataset)
    linhas_consolidado = [
        "=" * 70,
        "Resultados OCR - Tesseract",
        "=" * 70,
        f"{'Imagem':>10}  {'Real':>9}  {'Predito':>9}  {'Acertos':>9}  {'%':>6}",
        "-" * 70,
    ]

    # Acumuladores para o resumo final de acurácia.
    total_acertos_chars = 0
    total_chars = 0
    total_placas_completas = 0

    for nome_arq in arquivos:
        caminho = os.path.join(dir_dataset, nome_arq)
        print(f"[tesseract] {nome_arq}")

        # 1. Carrega a imagem (com suporte a caminhos Unicode).
        imagem = imread_unicode(caminho)
        if imagem is None:
            print(f"  -> não foi possível abrir a imagem.")
            continue

        # 2. Segmenta a placa. Se falhar, placa = imagem completa.
        bbox = localizar_placa(imagem)
        placa = extrair_placa(imagem, bbox=bbox)

        # 3. Salva o recorte em placas_extraidas/.
        base, _ = os.path.splitext(nome_arq)
        caminho_placa = os.path.join(dir_placas, f"{base}_placa.jpg")
        imwrite_unicode(caminho_placa, placa)

        # 4. Roda OCR em todas as variantes (crop com PSM 7, full com PSM 11).
        resultados_todos = []
        if bbox is not None:
            resultados_todos += _gerar_resultados(placa, "crop", CFG_LINHA)
        resultados_todos += _gerar_resultados(imagem, "full", CFG_ESPARSO)

        # 5. Escolhe a melhor saída.
        melhor_origem, texto_final, texto_bruto = escolher_melhor_resultado(resultados_todos)

        # 6. Compara com o gabarito.
        placa_real = GABARITO.get(nome_arq, "")
        acertos, total, acerto_total = comparar_placa(texto_final, placa_real)
        pct_placa = (acertos / total * 100) if total > 0 else 0.0
        total_acertos_chars += acertos
        total_chars += total
        if acerto_total:
            total_placas_completas += 1

        # 7. Grava arquivo individual com detalhamento.
        caminho_txt = os.path.join(dir_resultados, f"{base}.txt")
        with open(caminho_txt, "w", encoding="utf-8") as f:
            f.write(f"Imagem: {nome_arq}\n")
            f.write(f"Segmentação: {'OK' if bbox is not None else 'FALHA (usou imagem completa)'}\n")
            f.write(f"Origem/variante vencedora: {melhor_origem}\n")
            f.write(f"Placa real:        {placa_real}\n")
            f.write(f"Placa reconhecida: {texto_final}\n")
            f.write(f"Acertos: {acertos}/{total} ({pct_placa:.1f}%)")
            f.write(f"  {'PLACA CORRETA' if acerto_total else ''}\n")
            f.write("---- texto bruto do Tesseract ----\n")
            f.write(texto_bruto.strip() + "\n")
            f.write("---- todas as tentativas ----\n")
            for origem, texto in resultados_todos:
                limpo = limpar_texto_ocr(texto)
                f.write(f"  [{origem:>24}] {limpo}\n")

        marca = "OK" if acerto_total else "  "
        linhas_consolidado.append(
            f"{nome_arq:>10}  {placa_real:>9}  {texto_final:>9}  "
            f"{acertos}/{total:<2}       {pct_placa:5.1f}%  {marca}"
        )
        print(f"  -> {texto_final!r:12} (real: {placa_real}) acertos: {acertos}/{total} ({pct_placa:.0f}%)")

    # Resumo final com percentuais globais.
    pct_media_chars = (total_acertos_chars / total_chars * 100) if total_chars > 0 else 0.0
    pct_placas_completas = (total_placas_completas / len(arquivos) * 100) if arquivos else 0.0

    linhas_consolidado.append("-" * 70)
    linhas_consolidado.append(
        f"Caracteres corretos: {total_acertos_chars}/{total_chars} "
        f"({pct_media_chars:.1f}%)"
    )
    linhas_consolidado.append(
        f"Placas 100% corretas: {total_placas_completas}/{len(arquivos)} "
        f"({pct_placas_completas:.1f}%)"
    )
    linhas_consolidado.append("=" * 70)

    print()
    print("=" * 60)
    print("RESUMO TESSERACT")
    print(f"  Caracteres corretos:  {total_acertos_chars}/{total_chars} ({pct_media_chars:.1f}%)")
    print(f"  Placas 100% corretas: {total_placas_completas}/{len(arquivos)} ({pct_placas_completas:.1f}%)")
    print("=" * 60)

    caminho_consolidado = os.path.join(dir_resultados, "resultados_tesseract.txt")
    with open(caminho_consolidado, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas_consolidado) + "\n")
    print(f"\nConsolidado salvo em: {caminho_consolidado}")


if __name__ == "__main__":
    RAIZ = os.path.abspath(os.path.join(AQUI, ".."))
    processar_dataset(
        dir_dataset=os.path.join(RAIZ, "dataset"),
        dir_placas=os.path.join(RAIZ, "placas_extraidas"),
        dir_resultados=os.path.join(RAIZ, "resultados", "tesseract"),
    )
