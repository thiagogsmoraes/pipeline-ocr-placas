# Pipeline de Reconhecimento de Placas Veiculares

Pipeline de processamento de imagens para **segmentar**, **extrair** e **reconhecer**
placas veiculares brasileiras (padrão Mercosul), comparando duas abordagens de OCR:

- **Tesseract OCR** (clássico baseado em modelo LSTM)
- **EasyOCR** (rede neural profunda)

## Estrutura do projeto

```
pipeline_ocr/
├── README.md
├── requirements.txt
├── dataset/                     # 20 imagens de entrada (JPG)
├── placas_extraidas/            # placas recortadas pelo segmentador
├── resultados/
│   ├── tesseract/
│   │   ├── resultados_tesseract.txt   # consolidado com % de acerto
│   │   └── 1.txt ... 20.txt           # resultado individual por imagem
│   └── easyocr/
│       ├── resultados_easyocr.txt
│       └── 1.txt ... 20.txt
└── src/
    ├── segmentacao.py           # segmentação da placa (HSV + validação)
    ├── preprocessamento.py      # variantes de pré-processamento
    ├── utilitarios.py           # funções de limpeza/validação de texto
    ├── gabarito.py              # placas reais (ground truth) + comparação
    ├── pipeline_tesseract.py    # pipeline completo com Tesseract
    └── pipeline_easyocr.py      # pipeline completo com EasyOCR
```

## Instalação

### 1. Tesseract OCR (binário externo)

O pacote Python `pytesseract` é só um wrapper; ele precisa do executável
`tesseract.exe` instalado no sistema.

**Windows**
1. Baixe o instalador oficial em: https://github.com/UB-Mannheim/tesseract/wiki
   (procure a seção *Latest installer*, arquivo `tesseract-ocr-w64-setup-*.exe`).
2. Execute o instalador aceitando o caminho padrão
   `C:\Program Files\Tesseract-OCR`.
3. (Opcional) Na tela de opções, marque **Add to PATH**.
   Se não marcar, o pipeline consegue achar o binário automaticamente nos
   caminhos padrão de instalação.

**Linux (Debian/Ubuntu)**
```bash
sudo apt install tesseract-ocr
```

**macOS (Homebrew)**
```bash
brew install tesseract
```

Para conferir se ficou tudo certo:
```bash
tesseract --version
```

### 2. Dependências Python

```bash
pip install -r requirements.txt
```

O `requirements.txt` instala `opencv-python`, `numpy`, `pytesseract`, `easyocr`
e `Pillow`. O **EasyOCR não precisa de nada externo** — o modelo é baixado
automaticamente na primeira execução (~64 MB).

## Como executar

```bash
# Pipeline Tesseract (rápido, segundos)
python src/pipeline_tesseract.py

# Pipeline EasyOCR (mais lento; baixa o modelo na 1ª execução)
python src/pipeline_easyocr.py
```

Ao final da execução cada script imprime no terminal um **RESUMO** com:
- Caracteres corretos (total e percentual)
- Placas 100% corretas (total e percentual)

e grava em `resultados/<ferramenta>/resultados_<ferramenta>.txt` uma tabela
com a placa real, a placa reconhecida, nº de acertos e percentual, imagem
por imagem, mais o resumo final.

## Etapas do pipeline

### 1. Segmentação (`src/segmentacao.py`)

A segmentação procura a placa combinando uma estratégia baseada em **cor**
com validações geométricas e de conteúdo:

1. Detecta a faixa azul "BRASIL" do Mercosul (HSV + fechamento morfológico).
2. Filtra candidatos por aspecto da faixa (6–35), largura mínima e altura máxima.
3. Expande a faixa para baixo (fatores 3.3×, 4.5×, 6.0×, 8.0×) para formar o
   retângulo completo da placa.
4. Valida com aspecto final (1.5–10), brilho do corpo (≥ 50) e densidade de
   texto no corpo (0.015–0.20) — rejeita trim liso e áreas texturizadas.
5. Entre os candidatos válidos escolhe o de **maior densidade de texto**
   (placa real tem caracteres, falsos positivos não).

Se nada é encontrado, a imagem completa é usada como fallback.

### 2. Pré-processamento (`src/preprocessamento.py`)

Cinco variantes são geradas para cada placa:

| Variante          | Técnica                                                   |
|-------------------|-----------------------------------------------------------|
| `cinza`           | Escala de cinza simples, redimensionada para 120 px alt.  |
| `otsu`            | Blur gaussiano + binarização global Otsu.                 |
| `adaptativa`      | Blur mediano + threshold adaptativo gaussiano.            |
| `clahe_otsu`      | CLAHE (equalização local) + Otsu + abertura morfológica.  |
| `cinza_invertida` | Otsu com polaridade invertida.                            |

Rodamos OCR em todas elas e deixamos o pipeline escolher a melhor saída.

### 3. OCR

**Tesseract**: `--oem 3` (LSTM) com `--psm 7` sobre o crop e `--psm 11`
sobre a imagem completa. `tessedit_char_whitelist` restringe a saída a A-Z/0-9.

**EasyOCR**: leitor em inglês, CPU, `allowlist` A-Z/0-9, detecções ordenadas
da esquerda para a direita pelo bbox.

### 4. Seleção do melhor resultado

Rodamos OCR em 10 combinações (5 variantes × crop + imagem completa). A
escolha prioriza: (1) o texto que casa com o padrão brasileiro
`LLLNLNN` (Mercosul) ou `LLLNNNN` (antigo); (2) entre esses, o de maior
confiança (EasyOCR) ou menor ruído (Tesseract); (3) se nada casa, o texto
alfanumérico mais longo.

Também aplicamos substituições de confusão OCR típicas (`0↔O/Q/D`, `1↔I/L`,
`5↔S`, `8↔B`, `2↔Z`, `7↔T`, `4↔A`) para tentar casar o padrão.

## Análise comparativa

Veja o consolidado em `resultados/tesseract/resultados_tesseract.txt` e
`resultados/easyocr/resultados_easyocr.txt` para os percentuais de acerto
caractere a caractere e placa inteira.

**Observações gerais:**
- O **EasyOCR** é mais robusto à marca d'água diagonal presente em todas as
  placas do dataset, acertando mais placas inteiras do que o Tesseract.
- O **Tesseract** é significativamente mais rápido (segundos vs. ~1 min do
  EasyOCR), mas sensível a sombras, pequenas rotações e à marca d'água.
- Confusões clássicas (`0↔O`, `1↔I`, `4↔A`) aparecem nos dois, porém são
  mais frequentes no Tesseract.

## Dataset

20 imagens JPG de placas Mercosul brasileiras em `dataset/`.
Resoluções entre aproximadamente 400×700 e 900×1800 pixels, com marca
d'água diagonal característica sobre a área dos caracteres.
