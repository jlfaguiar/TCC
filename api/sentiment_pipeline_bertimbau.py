#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline de Análise de Sentimentos em Português Brasileiro
Versão otimizada para textos de redes sociais e comentários
Adaptado para uso com BERTimbau (neuralmind/bert-base-portuguese-cased)
"""

import torch
import re
import json
import time
import logging
import traceback
import os
from functools import lru_cache
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import pandas as pd
import spacy
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer
import string
import numpy as np
from collections import Counter
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, pipeline,
    BertModel, Trainer, TrainingArguments, DataCollatorWithPadding
)
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from tabulate import tabulate
import emoji
import seaborn as sns
import matplotlib.pyplot as plt

# Configuração de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Baixar recursos NLTK se necessário
try:
    stopwords.words('portuguese')
except LookupError:
    import nltk
    nltk.download('stopwords')
    nltk.download('rslp')

stop_words = set(stopwords.words('portuguese'))
stemmer = RSLPStemmer()

# Carrega modelo do Spacy
try:
    nlp = spacy.load("pt_core_news_sm")
except OSError:
    import spacy
    spacy.cli.download("pt_core_news_sm")
    nlp = spacy.load("pt_core_news_sm")

# Listas de adjetivos expandidas com termos de cinema e emojis
ADJETIVOS_POSITIVOS = {
    "bom", "boa", "ótimo", "ótima", "excelente", "incrível", "maravilhoso",
    "fantástico", "espetacular", "perfeito", "maravilha", "lindo", "linda",
    "belo", "bela", "legal", "massa", "show", "top", "foda", "demais", "bacana",
    "agradável", "prazeroso", "delicioso", "gostoso", "suave", "eficiente",
    "eficaz", "competente", "profissional", "qualificado", "inteligente",
    "esperto", "capaz", "competitivo", "vencedor", "campeão", "histórico",
    "memorável", "inesquecível", "brilhante", "genial", "maestral", "golaço",
    "defesaça", "craque", "matador", "gênio", "artilheiro", "maestro", "épico",
    "lendário", "impecável", "impressionante", "extraordinário", "fenomenal",
    "emocionante", "cativante", "bem-dirigido", ":coração_olhos:", ":palmas:",
    "tô morrendo", "aiii"
}

ADJETIVOS_NEGATIVOS = {
    "ruim", "péssimo", "horrível", "terrível", "falho", "fraco", "fraca",
    "pessimo", "desastroso", "catastrófico", "horrendo", "patético",
    "ridículo", "absurdo", "inaceitável", "insuportável", "decepcionante",
    "frustrante", "irritante", "chato", "aborrecido", "monótono", "tedioso",
    "desagradável", "incômodo", "problemático", "complicado", "difícil",
    "impossível", "inútil", "incompetente", "amador", "fracassado",
    "perdedor", "covarde", "medroso", "preguiçoso", "negligente",
    "vergonhoso", "lamentável", "deplorável", "triste", "deprimente",
    "roubo", "expulsão", "vendido", "manipulado", "vergonha", "fracasso",
    "burro", "lento", "perna de pau", "ridícula", "horrenda", "desonroso",
    "vergonhoso", "injusto", "tendencioso", "corrupto", "manipulado",
    "entediante", "mal-dirigido", "previsível", ":rosto_triste:", ":polegar_baixo:"
}

@dataclass
class PipelineMetrics:
    """Métricas de performance do pipeline"""
    tempo_processamento: float = 0.0
    tokens_processados: int = 0
    confianca_classificacao: float = 0.0
    score_bert: float = 0.0
    
    def to_dict(self):
        return {
            "tempo_ms": round(self.tempo_processamento * 1000, 2),
            "tokens": self.tokens_processados,
            "confianca": round(self.confianca_classificacao, 2),
            "bert_score": round(self.score_bert, 4)
        }

class PipelineMonitor:
    """Monitor de performance do pipeline"""
    
    def __init__(self):
        self.metrics_list: List[PipelineMetrics] = []
    
    def wrap_process(self, func):
        """Wrapper para monitorar processamento"""
        def wrapper(*args, **kwargs):
            start_time = time.time()
            
            try:
                result = func(*args, **kwargs)
                
                metrics = PipelineMetrics()
                metrics.tempo_processamento = time.time() - start_time
                metrics.tokens_processados = len(args[0].split()) if args else 0
                metrics.confianca_classificacao = self._calcular_confianca(result)
                metrics.score_bert = result.get("score_bert", 0.5)
                
                self.metrics_list.append(metrics)
                result["metrics"] = metrics.to_dict()
                
                return result
                
            except Exception as e:
                logger.error(f"[MONITOR] Erro: {e}")
                raise
        
        return wrapper
    
    def _calcular_confianca(self, result: Dict) -> float:
        """Calcula confiança baseada em múltiplos fatores"""
        adj_count = result.get("quantidade_adjetivos", 0)
        text_len = len(result.get("texto_processado", "").split())
        bert_score = result.get("score_bert", 0.5)
        
        confianca = bert_score
        if adj_count > 1:
            confianca = min(1.0, confianca + 0.2)
        if 5 < text_len < 100:
            confianca = min(1.0, confianca + 0.1)
        
        return round(confianca, 2)

    def get_estatisticas_geral(self) -> Dict:
        """Estatísticas gerais do monitor"""
        if not self.metrics_list:
            return {}
        
        tempos = [m.tempo_processamento for m in self.metrics_list]
        confiancas = [m.confianca_classificacao for m in self.metrics_list]
        
        return {
            "total_processamentos": len(self.metrics_list),
            "tempo_medio_ms": np.mean(tempos) * 1000,
            "confianca_medio": np.mean(confiancas),
            "tokens_totais": sum(m.tokens_processados for m in self.metrics_list)
        }

class AdvToAdjConverter:
    """Conversor de advérbios para adjetivos"""
    
    MAPPING = {
        "bem": "bom",
        "mal": "ruim",
        "muito": "excelente",
        "pouco": "fraco",
        "muito bem": "excelente",
        "muito mal": "péssimo",
        "tão bem": "ótimo",
        "tão mal": "horrível",
        "super": "incrível",
        "mega": "fantástico",
        "totalmente": "completamente",
        "bastante": "muito",
        "quase": "quase",
        "incrivelmente": "incrível"
    }
    
    def __init__(self, nlp):
        self.nlp = nlp
    
    def convert(self, texto: str) -> str:
        """Converte advérbios para adjetivos e trata negações"""
        if not texto:
            return texto
            
        texto_lower = texto.lower()
        # Trata negações e sarcasmo
        texto_lower = re.sub(r'\b(não|nem|nunca|jamais|sqn)\s+(\w+)', r'neg_\2', texto_lower)
        # Substitui advérbios por adjetivos
        for adv, adj in self.MAPPING.items():
            pattern = rf"\b{re.escape(adv)}\s+(?!{adv})"
            texto_lower = re.sub(pattern, adj, texto_lower)
        
        return texto_lower

@dataclass
class SentimentResult:
    """Resultado da análise de sentimento"""
    texto_original: str
    texto_limpo: str
    texto_processado: str
    sentimento: str
    sentimento_bert: str
    tokens_importantes: List[str]
    quantidade_adjetivos: int
    lista_adjetivos: List[str]
    score_bert: float
    metrics: Dict[str, Any]
    error: Optional[str] = None

    def to_dict(self):
        """Converte para dicionário"""
        return {
            "texto_original": self.texto_original,
            "texto_limpo": self.texto_limpo,
            "texto_processado": self.texto_processado,
            "sentimento": self.sentimento,
            "sentimento_bert": self.sentimento_bert,
            "tokens_importantes": self.tokens_importantes,
            "quantidade_adjetivos": self.quantidade_adjetivos,
            "lista_adjetivos": self.lista_adjetivos,
            "score_bert": self.score_bert,
            "metrics": self.metrics,
            "error": self.error
        }

class SentimentPipeline:
    """Pipeline principal de análise de sentimentos"""
    
    def __init__(self):
        self.tokenizer = None
        self.modelo_classificador = None
        self.modelo_embeddings = None
        self.clf = None
        self.converter = AdvToAdjConverter(nlp)
        self.monitor = PipelineMonitor()
        self._load_models()
        self._setup_label_mapping()

    def _setup_label_mapping(self):
        """Configura mapeamento de labels"""
        self.label_mapping = {
            'LABEL_0': 'Negativo', 'LABEL_1': 'Neutro', 'LABEL_2': 'Positivo',
            0: 'Negativo', 1: 'Neutro', 2: 'Positivo',
            'negative': 'Negativo', 'neutral': 'Neutro', 'positive': 'Positivo',
            'NEGATIVE': 'Negativo', 'NEUTRAL': 'Neutro', 'POSITIVE': 'Positivo'
        }

    def _load_models(self):
        """Carrega modelos com fallbacks"""
        try:
            model_name = "neuralmind/bert-base-portuguese-cased"
            logger.info(f"🔄 Carregando modelo BERTimbau {model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.modelo_classificador = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)
            
            self.modelo_embeddings = BertModel.from_pretrained(model_name)
            
            # Configura pipeline
            device = 0 if torch.cuda.is_available() else -1
            self.clf = pipeline(
                "sentiment-analysis",
                model=self.modelo_classificador,
                tokenizer=self.tokenizer,
                device=device,
                top_k=None
            )
            
            logger.info(f"✅ Modelos carregados! Device: {'CUDA' if device >= 0 else 'CPU'}")
            
        except Exception as e:
            logger.warning(f"⚠️ Erro ao carregar modelo principal: {e}")
            self._load_fallback_model()
    
    def _load_fallback_model(self):
        """Modelo fallback multilíngue"""
        try:
            logger.info("🔄 Carregando modelo fallback...")
            model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.modelo_classificador = AutoModelForSequenceClassification.from_pretrained(model_name)
            device = 0 if torch.cuda.is_available() else -1
            self.clf = pipeline(
                "sentiment-analysis",
                model=self.modelo_classificador,
                tokenizer=self.tokenizer,
                device=device,
                top_k=None
            )
            logger.info("✅ Modelo fallback carregado!")
        except Exception as e:
            logger.error(f"❌ Erro no fallback: {e}")
            raise RuntimeError("Não foi possível carregar nenhum modelo")

    def limpar_texto(self, texto: str) -> str:
        """Limpeza inteligente do texto com suporte a emojis"""
        if not texto:
            return ""
            
        # Converte emojis para texto
        texto = emoji.demojize(texto, language='pt')
        # Limpeza básica
        texto = texto.strip()
        
        # Remove ruído
        texto = re.sub(r'http[s]?://\S+', '', texto)  # URLs
        texto = re.sub(r'@\w+', '', texto)  # Mentions
        texto = re.sub(r'#\w+', '', texto)  # Hashtags
        texto = re.sub(r'\d+(?:\.\d+)?', '', texto)  # Números
        
        # Remove pontuação excessiva, preservando emojis
        texto = re.sub(r'[^\w\s.,!?;:\U0001F000-\U0001FFFF]', '', texto)
        texto = re.sub(r'\s+', ' ', texto).strip()
        
        # Remove stopwords, preservando emojis
        tokens = texto.lower().split()
        if len(tokens) > 3:
            tokens = [t for t in tokens if t not in stop_words or t.startswith(":")]
            texto = ' '.join(tokens)
        
        return texto.lower()

    def _extrair_tokens_importantes(self, texto: str, top_n: int = 5) -> List[str]:
        """Extrai tokens mais importantes"""
        if not texto or len(texto.split()) < 2:
            return texto.split()[:top_n]
        
        try:
            inputs = self.tokenizer(texto, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                outputs = self.modelo_embeddings(**inputs)
            
            if outputs.attentions:
                attentions = outputs.attentions[-1].mean(dim=1)[0]
                token_importance = attentions.mean(dim=0)
                
                token_ids = inputs["input_ids"][0]
                tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
                
                valid_pairs = []
                for i, (token, score) in enumerate(zip(tokens, token_importance)):
                    if (i > 0 and i < len(tokens) - 1 and
                        token not in ["[CLS]", "[SEP]", "[PAD]"] and 
                        not token.startswith("##") and 
                        len(token) > 1):
                        valid_pairs.append((token, score.item()))
                
                if valid_pairs:
                    sorted_tokens = sorted(valid_pairs, key=lambda x: x[1], reverse=True)
                    return [token for token, _ in sorted_tokens[:top_n]]
                    
        except Exception as e:
            logger.debug(f"Erro em tokens: {e}")
        
        tokens = texto.split()
        return [token for token, _ in Counter(tokens).most_common(top_n)]

    def _contar_adjetivos(self, texto: str) -> tuple[int, List[str]]:
        """Conta e lista adjetivos relevantes"""
        if not texto:
            return 0, []
            
        try:
            doc = nlp(texto)
            adjetivos = []
            
            for token in doc:
                token_lower = token.text.lower()
                if (token.pos_ == "ADJ" and 
                    len(token.text) > 2 and 
                    token_lower in (ADJETIVOS_POSITIVOS | ADJETIVOS_NEGATIVOS)):
                    adjetivos.append(token_lower)
            
            if not adjetivos:
                palavras = texto.lower().split()
                adjetivos = [p for p in palavras if p in (ADJETIVOS_POSITIVOS | ADJETIVOS_NEGATIVOS)]
            
            return len(adjetivos), adjetivos
            
        except Exception:
            palavras = texto.lower().split()
            adj_pos = [p for p in palavras if p in ADJETIVOS_POSITIVOS]
            adj_neg = [p for p in palavras if p in ADJETIVOS_NEGATIVOS]
            return len(adj_pos + adj_neg), adj_pos + adj_neg

    def _classificar_com_bert(self, texto: str) -> tuple[str, float]:
        """Classificação usando BERTimbau"""
        if not texto:
            return "Neutro", 0.5
            
        try:
            texto_input = texto[:512]
            result = self.clf(texto_input)
            
            if isinstance(result, list) and len(result) > 0:
                scores = result[0]
                best = max(scores, key=lambda x: x['score'])
                sentiment_score = best['score']
                label = best['label']
                
                if label in self.label_mapping:
                    sentiment = self.label_mapping[label]
                else:
                    label_lower = label.lower()
                    if any(word in label_lower for word in ['pos', 'positive']):
                        sentiment = "Positivo"
                    elif any(word in label_lower for word in ['neg', 'negative']):
                        sentiment = "Negativo"
                    else:
                        sentiment = "Neutro"
                
                return sentiment, sentiment_score
                
        except Exception as e:
            logger.debug(f"Erro BERTimbau: {e}")
        
        return "Neutro", 0.5

    def _ajustar_sentimento_por_adjetivos(self, texto: str, sentimento_bert: str, score_bert: float) -> tuple[str, float]:
        """Ajusta sentimento baseado em análise lexical"""
        if not texto:
            return sentimento_bert, score_bert
            
        try:
            _, adjetivos = self._contar_adjetivos(texto)
            
            if len(adjetivos) == 0:
                return sentimento_bert, score_bert
            
            positivos = len([a for a in adjetivos if a in ADJETIVOS_POSITIVOS])
            negativos = len([a for a in adjetivos if a in ADJETIVOS_NEGATIVOS])
            total_adjs = len(adjetivos)
            
            # Ajusta para negações
            negativos += sum(1 for a in adjetivos if a.startswith("neg_"))
            if any(a.endswith("sqn") for a in adjetivos):
                return "Negativo" if sentimento_bert == "Positivo" else "Positivo", score_bert
            
            threshold = 0.9 if score_bert > 0.8 else 0.6
            
            if total_adjs > 0:
                if positivos == total_adjs and positivos/total_adjs > threshold:
                    return "Positivo", min(1.0, score_bert + 0.2)
                elif negativos == total_adjs and negativos/total_adjs > threshold:
                    return "Negativo", min(1.0, score_bert + 0.2)
                elif positivos > negativos and positivos/(positivos+negativos) > threshold:
                    return "Positivo", min(1.0, score_bert + 0.15)
                elif negativos > positivos and negativos/(positivos+negativos) > threshold:
                    return "Negativo", min(1.0, score_bert + 0.15)
            
            ajuste = 0.05 if total_adjs > 1 else 0
            return sentimento_bert, min(1.0, score_bert + ajuste)
            
        except Exception as e:
            logger.debug(f"Erro ajuste adjetivos: {e}")
            return sentimento_bert, score_bert

    def _classificar_interno(self, comentario: str) -> Dict:
        """Pipeline interno de classificação"""
        try:
            if not comentario or len(comentario.strip()) < 2:
                return {
                    "sentimento": "Neutro", "score_bert": 0.0,
                    "texto_original": comentario, "texto_limpo": "",
                    "texto_processado": "", "tokens_importantes": [],
                    "quantidade_adjetivos": 0, "lista_adjetivos": [],
                    "metrics": {}
                }

            texto_limpo = self.limpar_texto(comentario)
            texto_processado = self.converter.convert(texto_limpo)
            
            sentimento_bert, score_bert = self._classificar_com_bert(texto_processado)
            
            tokens_importantes = self._extrair_tokens_importantes(texto_processado)
            quantidade_adjetivos, lista_adjetivos = self._contar_adjetivos(texto_processado)
            
            sentimento_final, score_final = self._ajustar_sentimento_por_adjetivos(
                texto_processado, sentimento_bert, score_bert
            )

            return {
                "texto_original": comentario,
                "texto_limpo": texto_limpo,
                "texto_processado": texto_processado,
                "sentimento": sentimento_final,
                "sentimento_bert": sentimento_bert,
                "tokens_importantes": tokens_importantes,
                "quantidade_adjetivos": quantidade_adjetivos,
                "lista_adjetivos": lista_adjetivos,
                "score_bert": score_final
            }

        except Exception as e:
            logger.error(f"Erro pipeline: {e}\n{traceback.format_exc()}")
            return {
                "texto_original": comentario,
                "sentimento": "Neutro",
                "sentimento_bert": "Neutro",
                "score_bert": 0.0,
                "tokens_importantes": [],
                "quantidade_adjetivos": 0,
                "lista_adjetivos": [],
                "error": str(e)
            }

    def classificar(self, comentario: str) -> Dict:
        """Método principal de classificação"""
        if not comentario or not comentario.strip():
            return {
                "texto_original": comentario,
                "sentimento": "Neutro",
                "sentimento_bert": "Neutro",
                "score_bert": 0.0,
                "tokens_importantes": [],
                "quantidade_adjetivos": 0,
                "lista_adjetivos": [],
                "metrics": {"tempo_ms": 0, "confianca": 0},
                "error": "Texto vazio"
            }
        
        return self.monitor.wrap_process(self._classificar_interno)(comentario)

    def classificar_batch(self, textos: List[str]) -> List[Dict]:
        """Classifica múltiplos textos"""
        return [self.classificar(texto) for texto in textos]

    def get_estatisticas(self) -> Dict:
        """Estatísticas de performance"""
        return self.monitor.get_estatisticas_geral()

    def fine_tune(self, df_train: pd.DataFrame, output_dir: str = "./fine_tuned_model_tcc", epochs: int = 3):
        """Realiza fine-tuning do modelo com o dataset de treino."""
        try:
            logger.info("🔄 Iniciando fine-tuning do modelo...")
            
            if self.tokenizer is None or self.modelo_classificador is None:
                raise ValueError("Tokenizer ou modelo não inicializado. Verifique _load_models.")
            
            # Converte DataFrame para Dataset
            dataset = Dataset.from_pandas(df_train[["Texto", "Sentimento"]])
            dataset = dataset.rename_column("Texto", "text").rename_column("Sentimento", "label")
            
            # Converte labels numéricos para categóricos
            label_map = {-1: "Negativo", 0: "Neutro", 1: "Positivo"}
            dataset = dataset.map(lambda x: {"label": label_map[x["label"]]})
            dataset = dataset.class_encode_column("label")
            
            # Pré-processamento
            def preprocess(examples):
                return self.tokenizer(examples["text"], truncation=True, max_length=512, padding="max_length")
            
            tokenized_dataset = dataset.map(preprocess, batched=True, num_proc=1)
            
            # Configura DataCollator para padding dinâmico
            data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer, padding=True, max_length=512)
            
            # Configura argumentos de treinamento
            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=16,
                per_device_eval_batch_size=16,
                warmup_steps=500,
                weight_decay=0.01,
                logging_dir="./logs",
                logging_steps=10,
                save_steps=500,
                save_total_limit=2
            )
            
            # Configura Trainer
            trainer = Trainer(
                model=self.modelo_classificador,
                args=training_args,
                train_dataset=tokenized_dataset,
                data_collator=data_collator
            )
            
            # Treina o modelo
            trainer.train()
            
            # Salva o modelo e tokenizer
            self.modelo_classificador.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
            logger.info(f"✅ Modelo fine-tuned e salvo em {output_dir}")
            
            # Recarrega o pipeline
            device = 0 if torch.cuda.is_available() else -1
            self.clf = pipeline(
                "sentiment-analysis",
                model=self.modelo_classificador,
                tokenizer=self.tokenizer,
                device=device,
                top_k=None
            )
            logger.info("✅ Pipeline atualizado com modelo fine-tuned")
            
        except Exception as e:
            logger.error(f"❌ Erro no fine-tuning: {e}\n{traceback.format_exc()}")
            raise

    def evaluate(self, df_test: pd.DataFrame, text_col: str = "Texto", label_col: str = "Sentimento") -> Dict:
        """Avalia o modelo no conjunto de teste."""
        y_true = df_test[label_col].map({-1: "Negativo", 0: "Neutro", 1: "Positivo"}).tolist()
        y_pred = []
        y_conf = []
        tempos = []

        logger.info("🚀 Avaliando modelo no conjunto de teste...")
        for texto in df_test[text_col]:
            ini = time.time()
            result = self.classificar(texto)
            fim = time.time()
            y_pred.append(result["sentimento"])
            y_conf.append(result["score_bert"])
            tempos.append((fim - ini) * 1000)

        # Calcula métricas
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average="weighted", labels=["Negativo", "Neutro", "Positivo"])
        prec, rec, f1_cls, support = precision_recall_fscore_support(
            y_true, y_pred, labels=["Negativo", "Neutro", "Positivo"], zero_division=0
        )

        # Matriz de confusão
        cm = confusion_matrix(y_true, y_pred, labels=["Negativo", "Neutro", "Positivo"])
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=["Negativo", "Neutro", "Positivo"], yticklabels=["Negativo", "Neutro", "Positivo"])
        plt.title("Matriz de Confusão")
        plt.ylabel("Real")
        plt.xlabel("Predito")
        plt.show()

        # Relatório
        logger.info("\n" + "="*80)
        logger.info("📈 RELATÓRIO DE AVALIAÇÃO")
        logger.info("="*80)
        logger.info(f"📊 Acurácia: {acc*100:.2f}%")
        logger.info(f"🎯 F1-Score (weighted): {f1:.3f}")
        logger.info(f"⏱️ Tempo médio: {np.mean(tempos):.1f}ms ± {np.std(tempos):.1f}ms")

        tabela = [[c, prec[i], rec[i], f1_cls[i], support[i]] for i, c in enumerate(["Negativo", "Neutro", "Positivo"])]
        logger.info("\n📋 PERFORMANCE POR CLASSE:")
        logger.info(tabulate(tabela, headers=["Classe", "Precisão", "Recall", "F1", "Suporte"], tablefmt="github"))

        return {
            "accuracy": acc,
            "f1_score": f1,
            "precision": prec,
            "recall": rec,
            "f1_per_class": f1_cls,
            "support": support,
            "tempo_medio_ms": np.mean(tempos),
        }

def load_and_split_dataset(file_path: str, text_col: str = "Texto", label_col: str = "Sentimento", test_size: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega e divide o dataset em treino e teste."""
    try:
        df = pd.read_excel(file_path)
        df = df.dropna(subset=[text_col, label_col])
        
        # Divide 70/30 com estratificação
        df_train, df_test = train_test_split(
            df, test_size=test_size, random_state=42, stratify=df[label_col]
        )
        logger.info(f"📂 Treino: {len(df_train)} exemplos ({len(df_train)/len(df)*100:.1f}%)")
        logger.info(f"📂 Teste: {len(df_test)} exemplos ({len(df_test)/len(df)*100:.1f}%)")
        return df_train, df_test
    except Exception as e:
        logger.error(f"❌ Erro ao carregar/dividir dataset: {e}")
        raise

if __name__ == "__main__":
    # Inicializa pipeline
    pipeline = SentimentPipeline()

    # Carrega e divide dataset
    file_path = "df_tweets_filme_excel.xlsx"
    df_train, df_test = load_and_split_dataset(file_path)

    # Realiza fine-tuning
    pipeline.fine_tune(df_train, output_dir="./fine_tuned_model_tcc", epochs=3)

    # Avalia no conjunto de teste
    metrics = pipeline.evaluate(df_test)

    # Teste rápido com exemplos
    textos_teste = [
        "O filme foi excelente, atuação incrível! 😍",
        "Que filme horrível, roteiro muito fraco. 😣",
        "O diretor estragou tudo, que decepção!",
        "A trilha sonora estava linda no cinema. 🎶",
        "Péssima escolha de elenco, não recomendo. 👎",
        "Invocação do Mal 4 foi top, amei!",
        "Aiii, to morrendo com esse trailer!"
    ]
    
    logger.info("\n📊 RESULTADOS RÁPIDOS:")
    logger.info("-" * 60)
    
    for i, texto in enumerate(textos_teste, 1):
        resultado = pipeline.classificar(texto)
        logger.info(f"{i:2d}. '{texto[:40]}...'")
        logger.info(f"    🎭 {resultado['sentimento']:<8} | 📈 {resultado['score_bert']:.3f}")
        logger.info(f"    💬 {', '.join(resultado['tokens_importantes'][:3])}")
        logger.info("")

    logger.info(f"📈 ESTATÍSTICAS: {pipeline.get_estatisticas()}")