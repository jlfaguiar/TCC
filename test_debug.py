from pipeline_functions import *

# Cria pipeline com contexto global
pipeline_sentimento = criar_pipeline_com_contexto("dados_classificados_sentimento - manual.xlsx")

# # Lista de comentários para testar
# comentarios_teste = [
#     "Esse jogador é horrível, tem que sair logo do time",
#     "Esse jogador é muito ruim, mds",
#     "O time jogou muito bem, vitória merecida",
#     "Hoje vai ter jogo entre Palmeiras e Corinthians",
#     "Essa é uma das melhores decisões de arbitragem",
#     "Nossa, que ótimo! O time perdeu de novo… parabéns para o treinador!",
#     "Que jogada perfeita… se a intenção era confundir os torcedores, foi sucesso total!"
# ]

comentarios_teste = [
    "O time jogou muito bem, vitória merecida",
    "Hoje vai ter jogo entre Palmeiras e Corinthians"
]

# Executa todos os testes
for i, comentario in enumerate(comentarios_teste, 1):
    resultado = pipeline_sentimento(comentario, top_k=3, temperatura=0.3)
    print(f"Teste {i}: {comentario}")
    print(resultado)
    print("-" * 50)
