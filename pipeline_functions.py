import torch
import re
from transformers import BertTokenizer, BertModel, BertForSequenceClassification, pipeline
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer, util
import pandas as pd
import spacy

# Carrega modelo e tokenizer
tokenizer = BertTokenizer.from_pretrained("./bertimbau-basic-sentimento")
modelo_classificador = BertForSequenceClassification.from_pretrained("./bertimbau-basic-sentimento")

modelo_embeddings = BertModel.from_pretrained("neuralmind/bert-base-portuguese-cased", output_attentions=True)
llm = Llama(model_path="./openhermes.gguf", n_ctx=2048, n_threads=4)

# Pipeline HuggingFace para classificação
clf = pipeline(
    "text-classification",
    model=modelo_classificador,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1
)

# Extrai tokens importantes pela atenção
def extrair_tokens_importantes(texto: str, top_n: int = 5):
    inputs = tokenizer(texto, return_tensors="pt")
    with torch.no_grad():
        outputs = modelo_embeddings(**inputs)

    attentions = outputs.attentions[-1][0]
    mean_attention = attentions.mean(dim=0).mean(dim=0)

    token_ids = inputs["input_ids"][0]
    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    tokens_ordenados = sorted(
        zip(tokens, mean_attention.tolist()), key=lambda x: x[1], reverse=True
    )

    return [
        tok for tok, peso in tokens_ordenados
        if tok not in ["[CLS]", "[SEP]", "[PAD]"] and not tok.startswith("##")
    ][:top_n]

# Limpa tags <think> que alguns modelos podem gerar
def remover_bloco_think(texto: str) -> str:
    return re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL).strip()

def limpar_reescrita(texto: str) -> str:
    # Remove blocos <think>...</think>
    texto = re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL)

    # Remove seções explicativas (ex: "---", "### Solution", "Here's one possible...")
    texto = re.sub(r"(?s)(---|\#\#\# Solution:).*", "", texto).strip()
    texto = re.sub(r"^\s*(resposta|comentário reescrito|texto reescrito|texto|comentário)\s*:\s*", "", texto, flags=re.IGNORECASE)
    # Se ainda sobrar explicação, pega só a última linha "frase útil"
    linhas = [linha.strip() for linha in texto.splitlines() if linha.strip()]
    if linhas:
        return linhas[-1]
    return texto.strip()

# LLM auxiliar via LM Studio (localhost)
def reescrever_com_llm(
    texto_original: str,
    tokens_relevantes: list[str],
    contexto: str = "",
    temperatura: float = 0.5
) -> dict:
    """
    Reescreve o comentário, detecta ironia e preserva tokens importantes.
    Garante que sempre retorne texto válido, mesmo se o LLM falhar.
    """

    # Prompt simplificado e claro
    prompt_base = f"""
    Você é um pré-processador textual para comentários de futebol.

    Regras:
    1. Detecte se há ironia ou sarcasmo no comentário. Ironia/sarcasmo é quando o autor diz algo, mas quer dizer o contrário ou de forma exagerada para criticar ou brincar. Responda apenas "Sim" ou "Não".
    2. Reescreva o comentário de forma clara, sem ironia, mantendo o mesmo sentido e tom emocional.
    3. Preserve todos os termos importantes, especialmente adjetivos e palavras que indicam intensidade, elogios ou críticas.
    4. Transforme TODOS os advérbios que indicam qualidade ou intensidade (como 'bem', 'mal', 'muito bem', 'muito mal') em adjetivos correspondentes.
    5. Use português do Brasil.
    6. Responda apenas com JSON válido:
    {{
    "ironico": "<Sim ou Não>",
    "texto_reescrito": "<comentário reescrito>"
    }}

    Contexto relevante (não altere o sentido):
    {contexto}

    Comentário original: "{texto_original}"
    Tokens importantes: {', '.join(tokens_relevantes)}
    """

    # Chamada ao LLM
    try:
        resposta = llm.create_completion(
            prompt=prompt_base,
            temperature=temperatura,
            max_tokens=300,
            seed=1
        )
        conteudo = resposta["choices"][0]["text"].strip()
    except Exception as e:
        print(f"[ERRO LLM]: {e}")
        conteudo = ""

    # Função de extração segura
    def extrair_chave_json(texto, chave):
        import json, re
        try:
            # Tenta encontrar JSON no texto
            match = re.search(r"{.*}", texto, flags=re.DOTALL)
            if match:
                data = json.loads(match.group())
                return data.get(chave, "")
        except Exception:
            return ""
        return ""

    # Extrai ironia e texto reescrito
    ironico = extrair_chave_json(conteudo, "ironico") or "Não"
    texto_reescrito = extrair_chave_json(conteudo, "texto_reescrito") or texto_original
    quantidade_adjetivos = extrair_chave_json(conteudo, "quantidade_adjetivos") or 0

    return {
        "ironico": ironico.capitalize(),
        "texto_reescrito": texto_reescrito,
        "quantidade_adjetivos": int(quantidade_adjetivos)
    }

# Lista de 100 adjetivos positivos (mais variados)
ADJETIVOS_POSITIVOS = [
    "bom", "ótimo", "excelente", "incrível", "maravilhoso", "fantástico", "espetacular",
    "agradável", "positivo", "leve", "rápido", "eficiente", "eficaz", "divertido",
    "amigável", "feliz", "brilhante", "inteligente", "forte", "rico", "saudável",
    "generoso", "proficiente", "valioso", "competente", "lindo", "simples", "grande",
    "impressionante", "estável", "equilibrado", "produtivo", "animado", "cheio",
    "promissor", "tranquilo", "brando", "vivo", "pacífico", "próspero", "flexível",
    "elegante", "valente", "amável", "acolhedor", "efervescente", "radiante",
    "satisfatório", "harmonioso", "encantador", "precoce", "apto", "sábio", "prestativo",
    "firme", "deslumbrante", "otimista", "vibrante", "inspirador", "agradável", "útil",
    "alegre", "fascinante", "tranquilo", "seguro", "brilhante", "excepcional", "fortificado",
    "acolhido", "cativante", "dinâmico", "vitorioso", "proativo", "resiliente", "competente",
    "talentoso", "cooperativo", "prudente", "efetivo", "eficiente", "determinado",
    "capaz", "engajado", "produtivo", "cativante", "generoso", "persistente", "valioso",
    "amigável", "agradável", "inspirador", "forte", "equilibrado", "saudável", "encorajador",
    "positivo"
]

# Lista de 100 adjetivos negativos (mais variados, incluindo "vergonha")
ADJETIVOS_NEGATIVOS = [
    "ruim", "péssimo", "horrível", "terrível", "falho", "lento", "difícil", "cansativo",
    "fraco", "insuportável", "desagradável", "negativo", "problemático", "confuso",
    "injusto", "defeituoso", "limitado", "irritante", "prejudicial", "desastroso",
    "incompetente", "desleal", "insucesso", "desvalorizado", "complicado", "hostil",
    "triste", "medíocre", "frustrante", "instável", "incerto", "desorganizado",
    "indesejável", "desconfortável", "dificultoso", "perigoso", "impróprio", "desanimado",
    "preocupante", "irreal", "descontrolado", "inaceitável", "ineficaz", "desmotivador",
    "impraticável", "desafiante", "desolador", "insatisfatório", "limitado", "desfavorável",
    "inadequado", "ineficiente", "incapaz", "vergonha", "insucesso", "insuportável",
    "problemático", "difícil", "falho", "horrendo", "atroz", "lamentável", "humilhante",
    "prejudicado", "insucesso", "impróprio", "pesado", "indigno", "desprezível", "ruim",
    "péssimo", "incompleto", "deficiente", "desagradável", "insuportável", "crítico",
    "irritante", "agressivo", "maléfico", "destrutivo", "hostil", "insucesso", "frustrante",
    "desastroso", "insuportável", "falho", "limitado", "insucesso", "insuportável", "desalinhado",
    "insucesso", "problemático", "insuportável", "difícil", "insucesso", "desagradável"
]

def ajustar_sentimento_por_adjetivos_e_palavras(texto: str, sentimento_atual: str = "Neutro") -> str:
    doc = nlp(texto)
    adjetivos_texto = [token.text.lower() for token in doc if token.pos_ == "ADJ"]

    if adjetivos_texto:
        positivos = [a for a in adjetivos_texto if a in ADJETIVOS_POSITIVOS]
        negativos = [a for a in adjetivos_texto if a in ADJETIVOS_NEGATIVOS]
        
        if positivos and not negativos:
            return "Positivo"
        elif negativos and not positivos:
            return "Negativo"
        elif positivos and negativos:
            return "Positivo" if len(positivos) >= len(negativos) else "Negativo"
    else:
        # Nenhum adjetivo: verifica palavras no texto
        texto_lower = texto.lower()
        palavras = texto_lower.split()
        for palavra in palavras:
            if palavra in ADJETIVOS_POSITIVOS:
                return "Positivo"
            elif palavra in ADJETIVOS_NEGATIVOS:
                return "Negativo"
        # Se nenhuma palavra relevante encontrada
        return "Neutro"

    return sentimento_atual

ADV_PARA_ADJ = {
    "bem": "bom",
    "muito bem": "excelente",
    "mal": "ruim",
    "muito mal": "péssimo"
}

def substituir_adv_por_adj_spacy(texto: str) -> str:
    """
    Substitui advérbios de qualidade/intensidade por adjetivos correspondentes.
    """
    texto_lower = texto.lower()
    # Substitui primeiro os casos compostos
    for adv_comp, adj in ADV_PARA_ADJ.items():
        if adv_comp in texto_lower:
            texto_lower = texto_lower.replace(adv_comp, adj)
    
    # Processa o texto com spaCy para substituir advérbios restantes
    doc = nlp(texto_lower)
    tokens_corrigidos = []
    for token in doc:
        if token.pos_ == "ADV" and token.text in ADV_PARA_ADJ:
            tokens_corrigidos.append(ADV_PARA_ADJ[token.text])
        else:
            tokens_corrigidos.append(token.text)
    
    return " ".join(tokens_corrigidos)

# Função principal de classificação
def classificar_sentimento(texto: str, temperatura: float = 0.5) -> dict:
    # Extrai tokens importantes
    tokens_relevantes = extrair_tokens_importantes(texto)

    # Reescreve texto e detecta ironia
    reescrita = reescrever_com_llm(texto, tokens_relevantes, temperatura=temperatura)
    texto_reescrito = reescrita["texto_reescrito"]
    ironico = reescrita["ironico"]

    print('Texto reescrito:', texto_reescrito)
    print('Ironico:', ironico)

    # Classifica sentimento do texto reescrito com BERT
    pred = clf(texto_reescrito)[0]["label"]
    sentimento = {
        "LABEL_0": "Negativo",
        "LABEL_1": "Neutro",
        "LABEL_2": "Positivo"
    }.get(pred, "Desconhecido")

    # Retorna JSON completo
    return {
        "texto_original": texto,
        "texto_reescrito": texto_reescrito,
        "ironico": ironico,
        "sentimento": sentimento,
        "tokens_importantes": tokens_relevantes
    }

# Carrega modelo do Spacy
nlp = spacy.load("pt_core_news_sm")

# Função para contar adjetivos corretamente
def contar_adjetivos(texto):
    doc = nlp(texto)
    adjetivos = [
        token.text for token in doc
        if token.pos_ == "ADJ" 
        and len(token.text) > 2  # ignora palavras muito curtas
        and not token.is_stop      # ignora palavras de função
    ]
    return len(adjetivos), adjetivos

def criar_pipeline_com_contexto(caminho_excel: str):
    # 1️⃣ Carrega os dados
    df = pd.read_excel(caminho_excel)

    # 2️⃣ Cria lista de todos os trechos (contexto global)
    contextos_global = [
        f"Tipo: {tipo}. Sentimento: {sent}. Texto: {texto}"
        for tipo, texto, sent in zip(df['Tipo'], df['Sentimento'], df['Texto'])
    ]

    # 3️⃣ Cria embeddings de todos os trechos (uma vez só)
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    embeddings_global = model.encode(contextos_global, convert_to_tensor=True)

    # 4️⃣ Função interna para recuperar contexto global
    def recuperar_contexto(comentario_novo, top_k=3):
        emb_query = model.encode(comentario_novo, convert_to_tensor=True)
        cos_scores = util.cos_sim(emb_query, embeddings_global)[0]
        top_results = cos_scores.topk(top_k)
        trechos_relevantes = [contextos_global[idx] for idx in top_results.indices]
        return "\n".join(trechos_relevantes)

    # 5️⃣ Função interna para classificar comentário usando contexto
    def classificar_com_contexto(comentario, top_k=3, temperatura=0.5):
        contexto_rag = recuperar_contexto(comentario, top_k=top_k)
        tokens_relevantes = extrair_tokens_importantes(comentario)

        resultado = reescrever_com_llm(
            texto_original=comentario,
            tokens_relevantes=tokens_relevantes,
            contexto=contexto_rag,
            temperatura=temperatura
        )

        # Reescrita pelo LLM
        texto_reescrito = resultado["texto_reescrito"]

        # Força substituição de advérbios por adjetivos
        texto_corrigido = substituir_adv_por_adj_spacy(texto_reescrito)

        # Print para debug
        print("Antes da substituição:", texto_reescrito)
        print("Depois da substituição:", texto_corrigido)

        # Atualiza resultado
        resultado["texto_reescrito"] = texto_corrigido

        # Conta adjetivos
        quantidade_adjetivos, lista_adjetivos = contar_adjetivos(texto_corrigido)
        resultado["quantidade_adjetivos"] = quantidade_adjetivos
        resultado["lista_adjetivos"] = lista_adjetivos

        # Classificação BERT
        texto_reescrito = resultado["texto_reescrito"]
        pred = clf(texto_reescrito)[0]["label"]
        sentimento = {
            "LABEL_0": "Negativo",
            "LABEL_1": "Neutro",
            "LABEL_2": "Positivo"
        }.get(pred, "Desconhecido")

        # Ajusta sentimento considerando adjetivos e palavras-chave
        sentimento = ajustar_sentimento_por_adjetivos_e_palavras(texto_reescrito, sentimento_atual=sentimento)

        resultado["sentimento"] = sentimento
        resultado["tokens_importantes"] = tokens_relevantes
        return resultado

    return classificar_com_contexto



print('Pipeline functions carregado')
