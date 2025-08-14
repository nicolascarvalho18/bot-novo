import os
import openai
import pickle
import sqlite3
from datetime import datetime
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import random

# ----- CARREGAR VARIÁVEL DE AMBIENTE -----
load_dotenv()  # lê o arquivo .env
openai.api_key = os.getenv("OPENAI_API_KEY")

DB_NAME = "atendimentos.db"
app = FastAPI()

# ----- CORS -----
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----- MODELO DE INTENÇÃO -----
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

def classificar_intencao(texto):
    texto_lower = texto.lower()
    # Palavras-chave bancárias com prioridade
    if any(x in texto_lower for x in [
        "boleto", "fatura", "cartão", "parcela", "atrasado", 
        "vencimento", "segunda via", "juros", "pagamento"
    ]):
        return "financeiro"
    X = vectorizer.transform([texto])
    return model.predict(X)[0]

# ----- MODELO DE DADOS -----
class Pergunta(BaseModel):
    texto: str

# ----- BANCO DE DADOS -----
def criar_tabela():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pergunta TEXT,
        resposta TEXT,
        intencao TEXT,
        data_hora TEXT
    )
    """)
    conn.commit()
    conn.close()

criar_tabela()

def salvar_log(pergunta, resposta, intencao):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO logs (pergunta, resposta, intencao, data_hora)
    VALUES (?, ?, ?, ?)
    """, (pergunta, resposta, intencao, datetime.now().isoformat()))
    conn.commit()
    conn.close()

# ----- FUNÇÃO DE RESPOSTA COM OPENAI -----
def gerar_resposta(pergunta):
    if not pergunta.strip():
        return "Por favor, digite uma pergunta válida."
    try:
        resposta_api = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Você é um assistente de atendimento ao cliente especializado em bancos e finanças."},
                {"role": "user", "content": pergunta}
            ],
            max_tokens=150
        )
        return resposta_api.choices[0].message.content.strip()
    except Exception:
        # fallback com respostas inventadas
        respostas_teste = [
            "Entendi, vou verificar para você.",
            "O boleto está em aberto e pode ser pago até o vencimento sem juros.",
            "Sua parcela atrasada gerou juros, mas podemos parcelar novamente.",
            "A fatura do cartão já está disponível no aplicativo do banco.",
            "Obrigado pelo elogio! Ficamos felizes que tenha gostado.",
            "Sentimos muito pela inconveniência, vamos resolver isso.",
            "Para segunda via de boleto, acesse nosso site ou app.",
            "Seu pagamento foi registrado com sucesso.",
            "Estamos analisando seu problema e retornaremos em breve.",
            "Por favor, forneça mais detalhes para que possamos ajudar."
        ]
        return random.choice(respostas_teste)

# ----- ROTAS -----
@app.get("/", response_class=HTMLResponse)
def raiz():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/perguntar")
def perguntar(dados: Pergunta):
    pergunta = dados.texto
    intencao = classificar_intencao(pergunta)
    resposta = gerar_resposta(pergunta)
    salvar_log(pergunta, resposta, intencao)
    return {"pergunta": pergunta, "resposta": resposta, "intencao": intencao}

@app.get("/logs")
def listar_logs():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM logs ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    return [
        {"id": r[0], "pergunta": r[1], "resposta": r[2], "intencao": r[3], "data_hora": r[4]}
        for r in rows
    ]
