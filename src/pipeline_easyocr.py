"""
Pipeline completo de reconhecimento de placas veiculares com EasyOCR.

Mesmo fluxo do pipeline Tesseract, porém usando o modelo baseado em
redes neurais do EasyOCR (mais lento, mas geralmente mais robusto em
texto em cenas naturais). O EasyOCR já possui pré-processamento interno,
mas ainda testamos nossas variantes para comparação justa.

Uso: python src/pipeline_easyocr.py
"""

import os
import sys
import cv2

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)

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

import easyocr  # noqa: E402


# Caracteres permitidos na saída (A-Z e 0-9).
ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def criar_leitor():
    """
    Cria o leitor EasyOCR configurado para inglês (abrange A-Z/0-9) e CPU.
    A primeira execução baixa os modelos (~64 MB) automaticamente.
    """
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def reconhecer_com_easyocr(leitor, imagem):
    """
    Executa EasyOCR na imagem; retorna (texto_concatenado, confianca_media).
    Ordena as detecções da esquerda para a direita para preservar a sequência.
    """
    try:
        deteccoes = leitor.readtext(
            imagem,
            allowlist=ALLOWLIST,
            detail=1,
            paragraph=False,
        )
    except Exception as e:
        print(f"    [aviso] EasyOCR falhou: {e}")
        return "", 0.0

    if not deteccoes:
        return "", 0.0

    # Ordena detecções por posição x do bbox (esquerda -> direita).
    def x_min(d):
        bbox, _, _ = d
        return min(p[0] for p in bbox)
    deteccoes.sort(key=x_min)

    textos = [d[1] for d in deteccoes]
    confiancas = [d[2] for d in deteccoes]
    return " ".join(textos), sum(confiancas) / len(confiancas)


def _gerar_resultados(leitor, imagem_bgr, origem: str):
    """Aplica todas as variantes de pré-processamento e roda EasyOCR em cada uma."""
    variantes = gerar_variantes(imagem_bgr)
    resultados = []
    for nome_var, img_var in variantes:
        texto, conf = reconhecer_com_easyocr(leitor, img_var)
        resultados.append((f"{origem}/{nome_var}", texto, conf))
    return resultados


def escolher_melhor_resultado(resultados):
    """
    Dentre todas as tentativas, seleciona a melhor saída:
      1. Prioriza resultados que casam com o padrão de placa; entre esses,
         o de maior confiança média.
      2. Se nada casa, devolve o de maior confiança geral.
    """
    casamentos = []
    for nome, bruto, conf in resultados:
        limpo = limpar_texto_ocr(bruto)
        placa = extrair_candidato_placa(limpo)
        if len(placa) == 7:
            casamentos.append((nome, placa, bruto, conf))

    if casamentos:
        casamentos.sort(key=lambda t: t[3], reverse=True)
        return casamentos[0]

    if not resultados:
        return "", "", "", 0.0
    resultados_ord = sorted(resultados, key=lambda t: t[2], reverse=True)
    nome, bruto, conf = resultados_ord[0]
    return nome, limpar_texto_ocr(bruto), bruto, conf


def processar_dataset(dir_dataset: str, dir_placas: str, dir_resultados: str):
    """Processa todas as imagens do dataset com o pipeline EasyOCR."""
    os.makedirs(dir_placas, exist_ok=True)
    os.makedirs(dir_resultados, exist_ok=True)

    print("Inicializando EasyOCR (pode baixar modelos na primeira execução)...")
    leitor = criar_leitor()

    arquivos = listar_imagens(dir_dataset)
    linhas_consolidado = [
        "=" * 70,
        "Resultados OCR - EasyOCR",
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
        print(f"[easyocr] {nome_arq}")

        # 1. Carrega a imagem (com suporte a caminhos Unicode).
        imagem = imread_unicode(caminho)
        if imagem is None:
            print(f"  -> não foi possível abrir a imagem.")
            continue

        # 2. Segmenta a placa. Se falhar, placa = imagem completa.
        bbox = localizar_placa(imagem)
        placa = extrair_placa(imagem, bbox=bbox)

        # 3. Salva o recorte em placas_extraidas/ (se já não existir).
        base, _ = os.path.splitext(nome_arq)
        caminho_placa = os.path.join(dir_placas, f"{base}_placa.jpg")
        if not os.path.exists(caminho_placa):
            imwrite_unicode(caminho_placa, placa)

        # 4. Roda EasyOCR em todas as variantes (crop + imagem completa).
        resultados_todos = []
        if bbox is not None:
            resultados_todos += _gerar_resultados(leitor, placa, "crop")
        resultados_todos += _gerar_resultados(leitor, imagem, "full")

        # 5. Escolhe a melhor saída.
        melhor_origem, texto_final, texto_bruto, conf_final = escolher_melhor_resultado(resultados_todos)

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
            f.write(f"Confiança média: {conf_final:.3f}\n")
            f.write(f"Acertos: {acertos}/{total} ({pct_placa:.1f}%)")
            f.write(f"  {'PLACA CORRETA' if acerto_total else ''}\n")
            f.write("---- texto bruto do EasyOCR ----\n")
            f.write(texto_bruto.strip() + "\n")
            f.write("---- todas as tentativas ----\n")
            for origem, bruto, conf in resultados_todos:
                limpo = limpar_texto_ocr(bruto)
                f.write(f"  [{origem:>24}] ({conf:.3f}) {limpo}\n")

        marca = "OK" if acerto_total else "  "
        linhas_consolidado.append(
            f"{nome_arq:>10}  {placa_real:>9}  {texto_final:>9}  "
            f"{acertos}/{total:<2}       {pct_placa:5.1f}%  {marca}"
        )
        print(f"  -> {texto_final!r:12} (real: {placa_real}) acertos: {acertos}/{total} ({pct_placa:.0f}%) conf={conf_final:.2f}")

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
    print("RESUMO EASYOCR")
    print(f"  Caracteres corretos:  {total_acertos_chars}/{total_chars} ({pct_media_chars:.1f}%)")
    print(f"  Placas 100% corretas: {total_placas_completas}/{len(arquivos)} ({pct_placas_completas:.1f}%)")
    print("=" * 60)

    caminho_consolidado = os.path.join(dir_resultados, "resultados_easyocr.txt")
    with open(caminho_consolidado, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas_consolidado) + "\n")
    print(f"\nConsolidado salvo em: {caminho_consolidado}")


if __name__ == "__main__":
    RAIZ = os.path.abspath(os.path.join(AQUI, ".."))
    processar_dataset(
        dir_dataset=os.path.join(RAIZ, "dataset"),
        dir_placas=os.path.join(RAIZ, "placas_extraidas"),
        dir_resultados=os.path.join(RAIZ, "resultados", "easyocr"),
    )
