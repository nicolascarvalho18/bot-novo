import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Dados de exemplo para treino
perguntas = [
    "Meu boleto está atrasado", "Não recebi a fatura", "Parcela do cartão não chegou",
    "Estou com problema no sistema", "O app travou", "Erro ao acessar minha conta",
    "Gostei do atendimento", "Ótimo serviço", "Excelente suporte",
    "Estou insatisfeito", "Serviço péssimo", "Muito ruim"
]

intencoes = [
    "financeiro", "financeiro", "financeiro",
    "suporte técnico", "suporte técnico", "suporte técnico",
    "elogio", "elogio", "elogio",
    "reclamação", "reclamação", "reclamação"
]

# Vetorização e treino do modelo
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(perguntas)
model = MultinomialNB()
model.fit(X, intencoes)

# Salvar modelo e vetor
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Classificador treinado e salvo com sucesso!")
