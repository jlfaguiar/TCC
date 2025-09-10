from pipeline_functions import classificar_sentimento
resultado = classificar_sentimento("Esse jogador é uma vergonha, tem que sair logo", temperatura=0.3)
print(resultado)

# Dataset de teste
# dataset = [
#     {"texto": "Esse time é horrível, nunca joga bem", "label": "Negativo"},
#     {"texto": "Jogo razoável, nada demais", "label": "Neutro"},
#     {"texto": "Que vitória maravilhosa, orgulho do time!", "label": "Positivo"},
#     {"texto": "O jogo é entre o Palmeiras e o Corinthians", "label": "Neutro"},
# ]


# for exemplo in dataset:
#     texto = exemplo["texto"]
#     label_real = exemplo["label"]

#     # Classifica com debug
#     resultado = classificar_sentimento(texto, temperatura=0.5, debug=True)

#     print("\n=== RESULTADO ===")
#     print("Texto original:", resultado["texto_original"])
#     print("Texto reescrito:", resultado["texto_reescrito"])
#     print("Ironia detectada:", resultado["ironico"])
#     print("Predição do sentimento:", resultado["sentimento"])
#     if "debug_explicacao" in resultado:
#         print("🔎 Explicação da LLM:\n", resultado["debug_explicacao"])
