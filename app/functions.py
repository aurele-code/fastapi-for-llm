


import numpy as np           # numpy : calculs sur des tableaux de nombres (abrégé "np")
import polars                # polars : lire et manipuler des tableaux de données (comme pandas)
import sentence_transformers # bibliothèque du modèle qui transforme un texte en vecteur
import sklearn               # scikit-learn : ici, pour calculer des distances entre vecteurs

# helper function = petite fonction d'aide, utilisée par l'API
def returnSearchResultIndexes(query: str,       # la question tapée par l'utilisateur (texte)
                              df: polars.LazyFrame,   # le tableau des vidéos (non encore chargé en mémoire)
                              model,            # le modèle qui transforme un texte en 384 nombres
                              dist) -> np.ndarray:    # la mesure de distance ; la fonction renvoie un tableau numpy
    """
    Function to return indexes of top search results
    """                                         # docstring : description de la fonction

    # 1. Transformer la question en vecteur
    query_embedding = model.encode(query)       # "tuto llm youtube" exemple de recherche que l'utilisateur peut faire-> 384 nombres, forme (384,)
    query_embedding = query_embedding.reshape(1, -1)   # forme (1, 384) : 1 ligne, comme attendu par sklearn

    # 2. Distance entre la question et chaque vidéo
    titres = df.select(df.columns[4:388]).collect()         # colonnes 4 à 387 = embedding du TITRE de chaque vidéo
    transcriptions = df.select(df.columns[388:]).collect()   # colonnes 388 et + = embedding de la TRANSCRIPTION
    dist_arr = dist.pairwise(titres, query_embedding) \
             + dist.pairwise(transcriptions, query_embedding)
    # pairwise = distance de chaque vidéo à la question -> tableau (nb_vidéos, 1)
    # on additionne : une vidéo est proche si son titre ET son contenu ressemblent à la question

    # 3. Paramètres de la recherche
    threshold = 40     # seuil : au-delà de 40, la vidéo est jugée hors sujet (choisi "à l'œil")
    top_k = 5          # on renvoie au maximum 5 vidéos

    # 4. Garder les vidéos sous le seuil
    distances = dist_arr.flatten()                            # (nb_vidéos, 1) -> liste simple (nb_vidéos,)
    idx_below_threshold = np.argwhere(distances < threshold).flatten()
    # distances < 40 -> [True, False, True, ...] ; argwhere -> les POSITIONS des True, ex. [0, 2]

    # 5. Les trier de la plus proche à la plus lointaine
    idx_sorted = np.argsort(distances[idx_below_threshold])
    # distances retenues, ex. [35, 22] ; argsort -> l'ordre qui trie : [1, 0] (22 est le plus petit)

    # 6. Renvoyer les numéros des 5 meilleures vidéos
    return idx_below_threshold[idx_sorted][:top_k]
    # [0, 2] remis dans l'ordre [1, 0] -> [2, 0] ; [:5] garde les 5 premières