r"""
Teste les modèles ALLEGRI sur un dossier d'images (ex. images prises à l'hôpital).

Deux modes :
  --modele yolo    : YOLO11 (imagekernel.ipynb / mala.ipynb), inférence par tuiles 1024 px via SAHI,
                     comme à l'entraînement. Il faut le fichier de poids best.pt.
  --modele frcnn   : pipeline Faster R-CNN + ResNet-50 (2stage_model.py). Il faut 2stage_model.py,
                     best_modelD.pth et best_modelC.pth dans le même dossier que ce script.

Vérité terrain : si les images sont rangées dans des sous-dossiers (ex. CAPTURES/Escherichia coli/0018.bmp),
le nom du sous-dossier est pris comme espèce attendue. Sinon, fournir --verite.

Sorties (dans --sortie) :
  - une image annotée par image testée
  - resultats.csv : nb de détections + 3 classes les plus probables pour l'image entière
  - si --verite est fourni (CSV avec colonnes fichier;attendu), une colonne "correct"

Exemples (PowerShell) :
  pip install ultralytics sahi
  python tester_images.py --modele yolo --poids bestGramm.pt --images .\CAPTURES --sortie resultats_yolo
  python tester_images.py --modele frcnn --images .\CAPTURES --sortie resultats_frcnn
"""
import argparse
import csv
import importlib.util
from collections import defaultdict
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def lister_images(dossier):
    """Toutes les images du dossier et de ses sous-dossiers.
    Si une image est dans un sous-dossier, le nom du sous-dossier sert de vérité terrain."""
    racine = Path(dossier)
    images = sorted(p for p in racine.rglob("*") if p.suffix.lower() in EXTENSIONS)
    attendus = {}
    for p in images:
        if p.parent != racine:
            attendus[cle(p, racine)] = p.parent.name
    return images, attendus


def cle(p, racine):
    return str(p.relative_to(racine)).replace("\\", "/")


def nettoyer(nom):
    return nom.replace("\xa0", " ").replace("_", " ").strip()


def genre(nom):
    nom = nettoyer(nom)
    if nom.lower().startswith("carbapenem"):
        return "klebsiella"
    return nom.split()[0].lower() if nom else ""


# Gram et forme par genre (d'après dataset_index.csv, Abiotrophia corrigée en cocci)
GRAM_FORME = {
    "acinetobacter": "Gram- bacille", "abiotrophia": "Gram+ cocci", "bacillus": "Gram+ bacille",
    "brucella": "Gram- bacille", "bacteroides": "Gram- bacille", "candida": "levure", "canidia": "levure",
    "citrobacter": "Gram- bacille", "citrobater": "Gram- bacille", "clostridium": "Gram- bacille",
    "cardiobacterium": "Gram- bacille", "cryptococcus": "levure", "corynebacterium": "Gram+ bacille",
    "dialister": "Gram- bacille", "enterococcus": "Gram+ cocci", "enterobacter": "Gram- bacille",
    "escherichia": "Gram- bacille", "eggerthella": "Gram+ bacille", "fusobacterium": "Gram- bacille",
    "granulicatella": "Gram+ cocci", "gemella": "Gram+ cocci", "kocuria": "Gram+ cocci",
    "klebsiella": "Gram- bacille", "listeria": "Gram+ bacille", "lactobacillus": "Gram+ bacille",
    "micrococcus": "Gram+ cocci", "propionibacterium": "Gram+ bacille", "pseudomonas": "Gram- bacille",
    "parvimonas": "Gram+ cocci", "salmonella": "Gram- bacille", "staphylococcus": "Gram+ cocci",
    "streptococcus": "Gram+ cocci", "serratia": "Gram- bacille", "trichosporon": "levure",
    "veillonella": "Gram- cocci",
}


def conclusion_par_image(detections):
    """detections = liste de (classe, score). Score total par classe -> 3 meilleures."""
    total = defaultdict(float)
    for classe, score in detections:
        total[classe] += score
    somme = sum(total.values()) or 1.0
    top = sorted(total.items(), key=lambda kv: kv[1], reverse=True)[:3]
    return [(c, s / somme) for c, s in top]


# ----------------------------------------------------------------------------- YOLO + SAHI
def charger_yolo(poids, conf):
    from sahi import AutoDetectionModel
    derniere_erreur = None
    # le nom du type de modèle dépend de la version de SAHI
    for type_modele in ("ultralytics", "yolo11", "yolov8"):
        try:
            return AutoDetectionModel.from_pretrained(
                model_type=type_modele, model_path=poids,
                confidence_threshold=conf, device="cpu")
        except Exception as e:  # type inconnu pour cette version de SAHI
            derniere_erreur = e
    raise RuntimeError(f"Impossible de charger {poids} avec SAHI : {derniere_erreur}")


def tester_yolo(images, racine, poids, conf, sortie):
    from sahi.predict import get_sliced_prediction
    modele = charger_yolo(poids, conf)
    resultats = []
    for i, img in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img.name}")
        res = get_sliced_prediction(
            str(img), modele,
            slice_height=1024, slice_width=1024,          # même taille de tuile qu'à l'entraînement
            overlap_height_ratio=0.2, overlap_width_ratio=0.2,
            verbose=0)
        dets = [(nettoyer(p.category.name), float(p.score.value)) for p in res.object_prediction_list]
        nom_sortie = cle(img, racine).replace("/", "__").rsplit(".", 1)[0] + "_annote"
        res.export_visuals(export_dir=str(sortie), file_name=nom_sortie, hide_conf=False)
        resultats.append((cle(img, racine), dets))
    return resultats


# ----------------------------------------------------------------------------- Faster R-CNN + ResNet
def tester_frcnn(images, racine, conf, sortie):
    script = Path(__file__).with_name("2stage_model.py")
    spec = importlib.util.spec_from_file_location("deux_etapes", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pipeline = mod.MicroorganismPipeline(
        detector_checkpoint=str(script.with_name("best_modelD.pth")),
        classifier_checkpoint=str(script.with_name("best_modelC.pth")),
        detection_confidence=conf, classification_threshold=0.3, device="cpu")
    # correction D1 du rapport : sinon limité à 100 détections par image
    pipeline.detector.model.roi_heads.detections_per_img = 300

    resultats = []
    for i, img in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img.name}")
        r = pipeline.process_image(str(img))
        nom_sortie = cle(img, racine).replace("/", "__").rsplit(".", 1)[0] + "_annote.jpg"
        pipeline.visualize_results(r, output_path=str(Path(sortie) / nom_sortie), show=False)
        dets = [(nettoyer(d["class_name"]), d["detection_confidence"] * d["classification_confidence"])
                for d in r["detections"]]
        resultats.append((cle(img, racine), dets))
    return resultats


# ----------------------------------------------------------------------------- main
def lire_verite(chemin):
    if not chemin:
        return {}
    with open(chemin, newline="", encoding="utf-8-sig") as f:
        lecteur = csv.DictReader(f, delimiter=";")
        return {ligne["fichier"].strip(): ligne["attendu"].strip() for ligne in lecteur}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", choices=["yolo", "frcnn"], required=True)
    ap.add_argument("--images", required=True, help="dossier contenant les images à tester")
    ap.add_argument("--poids", help="best.pt (mode yolo)")
    ap.add_argument("--conf", type=float, default=0.25, help="seuil de confiance")
    ap.add_argument("--sortie", default="resultats_test")
    ap.add_argument("--verite", help="CSV ; séparé par ';' avec colonnes fichier;attendu")
    a = ap.parse_args()

    images, verite = lister_images(a.images)
    if not images:
        raise SystemExit(f"Aucune image trouvée dans {a.images}")
    verite.update(lire_verite(a.verite))
    Path(a.sortie).mkdir(parents=True, exist_ok=True)
    print(f"{len(images)} images, dont {len(verite)} avec une espèce attendue")

    if a.modele == "yolo":
        if not a.poids:
            raise SystemExit("--poids best.pt est obligatoire en mode yolo")
        resultats = tester_yolo(images, Path(a.images), a.poids, a.conf, a.sortie)
    else:
        resultats = tester_frcnn(images, Path(a.images), a.conf, a.sortie)

    chemin_csv = Path(a.sortie) / "resultats.csv"
    n_eval = n_genre = n_gram = 0
    with open(chemin_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["fichier", "attendu", "nb_detections", "top1", "part_top1", "top2", "top3",
                    "genre_ok", "gram_forme_attendu", "gram_forme_predit", "gram_forme_ok"])
        for nom, dets in resultats:
            top = conclusion_par_image(dets)
            noms = [c for c, _ in top] + ["", "", ""]
            attendu = verite.get(nom, "")
            genre_ok = gf_att = gf_pred = gf_ok = ""
            if attendu:
                n_eval += 1
                gf_att = GRAM_FORME.get(genre(attendu), "?")
                if top:
                    genre_ok = "oui" if genre(attendu) == genre(top[0][0]) else "non"
                    gf_pred = GRAM_FORME.get(genre(top[0][0]), "?")
                    gf_ok = "oui" if gf_att == gf_pred and gf_att != "?" else "non"
                else:
                    genre_ok = gf_ok = "non (rien détecté)"
                n_genre += genre_ok == "oui"
                n_gram += gf_ok == "oui"
            w.writerow([nom, attendu, len(dets), noms[0], f"{top[0][1]:.2f}" if top else "",
                        noms[1], noms[2], genre_ok, gf_att, gf_pred, gf_ok])
            print(f"  {nom}: {len(dets)} détections, top1 = {noms[0] or '-'}"
                  + (f" | attendu {attendu} | genre {genre_ok} | Gram/forme {gf_ok}" if attendu else ""))

    if n_eval:
        print(f"\nBon genre en top1      : {n_genre}/{n_eval}")
        print(f"Bon Gram + bonne forme : {n_gram}/{n_eval}")
    print(f"\nRésultats : {chemin_csv}  |  images annotées : {a.sortie}")


if __name__ == "__main__":
    main()
