from fastapi import FastAPI
import polars as pl
from sentence_transformers import SentenceTransformer
from sklearn.metrics import DistanceMetric
import numpy as np
from pathlib import Path
from app.functions import returnSearchResultIndexes

# dossier des données, trouvé à partir de l'emplacement de ce fichier
# (marche quel que soit le dossier depuis lequel on lance)
DATA_DIR = Path(__file__).parent  / "data"

#define model info
model_name = "all-MiniLM-L6-v2"
model_path = DATA_DIR / model_name

#load model
model=SentenceTransformer(str(model_path))

#load video index
df= pl.scan_parquet(DATA_DIR / "video-index.parquet")

#create distance metric objet
dist_name= 'manhattan'
dist= DistanceMetric.get_metric(dist_name)

#create FastAPI object
app = FastAPI()

#API operations
@app.get("/")
def health_check():
    return {'health_check': 'OK'}

@app.get ("/info")
def info():
    return {'name' : 'yt-search', 'description': "Search API for Shaw Talebi's YouTube videos."}

@app.get("/search")
def search(query : str):
    idx_result=returnSearchResultIndexes(query,df,model,dist)
    return df.select (['title','video_id']).collect()[idx_result].to_dict(as_series=False)


# permet de lancer le serveur avec le bouton Run (python main.py)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)