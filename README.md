## Instalação
1. Clone o repositório
2. Instale dependências:
   pip install -r requirements.txt
3. Treine o classificador de intenção:
   python classifier.py
4. Configure a chave OpenAI no main.py

## Rodar servidor
uvicorn main:app --reload

## Acessar interface web
http://127.0.0.1:8000/

## Teste
Digite perguntas bancárias ou de suporte para ver a IA responder.git push -u origin main
