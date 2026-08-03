# Dockerfile — image de l'API de prevision MyWafacash (squelette, etape 11).
# La logique complete (CMD, healthcheck, etc.) sera ecrite lors de la
# conversation dediee a l'etape 11 du plan de travail.

FROM python:3.11-slim

WORKDIR /app

# Installer les dependances d'abord (mise en cache des layers Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code source et la configuration
COPY src/ src/
COPY config/ config/

# NB : models_saved/ n'est PAS copie dans l'image — il sera monte en volume
# au lancement du conteneur (cf. docker-compose.yml), pour ne pas reconstruire
# l'image a chaque reentrainement.

# Port de l'API FastAPI
EXPOSE 8000

# CMD a completer a l'etape 11, par exemple :
# CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
